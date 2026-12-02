//! Rank-local sample orders for synchronous data-parallel training.

use std::collections::TryReserveError;
use std::fmt;

#[derive(Debug)]
pub enum DistributedSamplerError {
    InvalidRank { rank: usize, num_replicas: usize },
    Allocation(TryReserveError),
}

impl fmt::Display for DistributedSamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRank { rank, num_replicas } => {
                write!(f, "rank {rank} must be below replica count {num_replicas}")
            }
            Self::Allocation(error) => write!(f, "cannot allocate sample indices: {error}"),
        }
    }
}

impl std::error::Error for DistributedSamplerError {}

/// Partitions a fixed-size dataset like PyTorch's CPU `DistributedSampler`.
/// Give each worker its own rank and the same dataset length, seed and epoch.
/// By default the sampler shuffles and pads from the front of the permutation
/// so every worker receives the same number of samples.
///
/// Before each epoch, call `set_epoch` and pass `indices()?` to
/// `DataLoader::with_indices`. To resume mid-epoch, regenerate the same
/// rank's indices for that epoch before loading the DataLoader checkpoint.
#[derive(Debug, Clone)]
pub struct DistributedSampler {
    dataset_len: usize,
    num_replicas: usize,
    rank: usize,
    shuffle: bool,
    drop_last: bool,
    seed: u64,
    epoch: u64,
}

impl DistributedSampler {
    pub fn new(
        dataset_len: usize,
        num_replicas: usize,
        rank: usize,
    ) -> Result<Self, DistributedSamplerError> {
        if rank >= num_replicas {
            return Err(DistributedSamplerError::InvalidRank { rank, num_replicas });
        }
        Ok(Self {
            dataset_len,
            num_replicas,
            rank,
            shuffle: true,
            drop_last: false,
            seed: 0,
            epoch: 0,
        })
    }

    pub fn with_shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    pub fn with_drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }

    /// Sample count on this rank, before the DataLoader's own batch policy.
    pub fn len(&self) -> usize {
        if self.drop_last {
            self.dataset_len / self.num_replicas
        } else {
            self.dataset_len.div_ceil(self.num_replicas)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn indices(&self) -> Result<Vec<usize>, DistributedSamplerError> {
        let count = self.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut shard = Vec::new();
        shard
            .try_reserve_exact(count)
            .map_err(DistributedSamplerError::Allocation)?;
        let permutation = if self.shuffle {
            Some(cpu_randperm(
                self.dataset_len,
                self.seed.wrapping_add(self.epoch),
            )?)
        } else {
            None
        };
        let sample = |index: usize| permutation.as_ref().map_or(index, |order| order[index]);
        shard.extend(
            (self.rank..self.dataset_len)
                .step_by(self.num_replicas)
                .take(count)
                .map(sample),
        );
        if shard.len() < count {
            // This rank missed the final partial group. It gets one padded
            // sample, cycling even when there are more ranks than samples.
            let remainder = self.dataset_len % self.num_replicas;
            shard.push(sample((self.rank - remainder) % self.dataset_len));
        }
        Ok(shard)
    }
}

// CPU randperm uses the original 32-bit MT19937 seed expansion and forward
// Fisher-Yates draws. Other ft-data samplers retain their existing RNG streams.
struct Mt19937 {
    state: [u32; 624],
    cursor: usize,
}

impl Mt19937 {
    fn new(seed: u64) -> Self {
        let mut state = [0_u32; 624];
        state[0] = seed as u32;
        for i in 1..state.len() {
            let previous = state[i - 1];
            state[i] = (previous ^ (previous >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self { state, cursor: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.cursor == self.state.len() {
            for i in 0..624 {
                let joined =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let odd_mask = 0_u32.wrapping_sub(joined & 1);
                self.state[i] =
                    self.state[(i + 397) % 624] ^ (joined >> 1) ^ (0x9908_b0df & odd_mask);
            }
            self.cursor = 0;
        }
        let mut value = self.state[self.cursor];
        self.cursor += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }
}

fn cpu_randperm(len: usize, seed: u64) -> Result<Vec<usize>, DistributedSamplerError> {
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(len)
        .map_err(DistributedSamplerError::Allocation)?;
    let mut rng = Mt19937::new(seed);
    if len < (u32::MAX / 20) as usize {
        indices.extend(0..len);
        for i in 0..len.saturating_sub(1) {
            let j = i + rng.next_u32() as usize % (len - i);
            indices.swap(i, j);
        }
    } else {
        // The ATen large-dataset path draws 64 bits for inside-out Fisher-Yates.
        for i in 0..len {
            let draw = (u64::from(rng.next_u32()) << 32) | u64::from(rng.next_u32());
            let j = (draw % (i as u64 + 1)) as usize;
            indices.push(i);
            indices.swap(i, j);
        }
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributed_sampler_replays_cpu_randperm_across_epochs_and_ranks() {
        // torch.randperm(10) for CPU generators seeded with 0 and 1.
        let expected = [
            [4, 1, 7, 5, 3, 9, 0, 8, 6, 2],
            [5, 6, 1, 2, 0, 8, 9, 3, 7, 4],
        ];
        for (epoch, order) in expected.iter().enumerate() {
            for rank in 0..3 {
                let mut sampler = DistributedSampler::new(10, 3, rank).unwrap();
                sampler.set_epoch(epoch as u64);
                let expected = (rank..12)
                    .step_by(3)
                    .map(|i| order[i % 10])
                    .collect::<Vec<_>>();
                assert_eq!(sampler.indices().unwrap(), expected);
                assert_eq!(sampler.indices().unwrap(), expected);
                assert_eq!(
                    sampler.with_drop_last(true).indices().unwrap(),
                    expected[..3]
                );
            }
        }
        let order = DistributedSampler::new(1100, 1, 0)
            .unwrap()
            .with_seed(123456)
            .indices()
            .unwrap();
        assert_eq!(&order[..5], &[765, 311, 372, 918, 508]);
        assert_eq!(&order[1095..], &[274, 108, 36, 1001, 73]);
    }

    #[test]
    fn distributed_sampler_balances_small_empty_and_uneven_datasets() {
        assert!(DistributedSampler::new(10, 0, 0).is_err());
        assert!(DistributedSampler::new(10, 3, 3).is_err());
        for size in 0..17 {
            for workers in 1..10 {
                for drop_last in [true, false] {
                    let mut seen = vec![0; size];
                    for rank in 0..workers {
                        let sampler = DistributedSampler::new(size, workers, rank)
                            .unwrap()
                            .with_shuffle(false)
                            .with_drop_last(drop_last);
                        let indices = sampler.indices().unwrap();
                        assert_eq!(indices.len(), sampler.len());
                        for (i, index) in indices.into_iter().enumerate() {
                            assert_eq!(index, (rank + i * workers) % size);
                            seen[index] += 1;
                        }
                    }
                    let total = if drop_last {
                        size / workers
                    } else {
                        size.div_ceil(workers)
                    } * workers;
                    for (index, count) in seen.into_iter().enumerate() {
                        assert_eq!(count, total / size + usize::from(index < total % size));
                    }
                }
            }
        }
    }

    #[test]
    fn distributed_sampler_unshuffled_shard_does_not_build_a_global_permutation() {
        let sampler = DistributedSampler::new(usize::MAX, usize::MAX - 1, usize::MAX - 2)
            .unwrap()
            .with_shuffle(false);
        assert_eq!(sampler.indices().unwrap(), [usize::MAX - 2, usize::MAX - 3]);
    }
}

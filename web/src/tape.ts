/**
 * The tape figure's readouts that take room: the execution order, the queue counts and the size of the
 * ledger. The build writes them from its own run of the tape into the page, and the page writes them
 * again from each run in this tab, with these same functions, so the figure keeps its size when the
 * page's run comes back.
 */
export const escape = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

/** One chip per node, in the order the backward pass visited them: its id, then its name. */
export const orderItems = (nodes: { id: number; name: string }[], order: number[]) =>
  order.map((id) => `<li><span class="num">${id}</span> ${escape(nodes.find((n) => n.id === id)?.name ?? String(id))}</li>`).join("");

export const queueText = (q: { pushes: number; pops: number; max: number }) => `${q.pushes} pushes, ${q.pops} pops, at most ${q.max} waiting`;

export const ledgerCount = (evidence: unknown[]) => `(${evidence.length} entries)`;

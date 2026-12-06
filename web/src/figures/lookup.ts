/** Look up an op: every public name, searched the way people type PyTorch names, or listed by family. */
import { config } from "../client/engine";
import { fmt } from "../labs";
import { KIND, idle, listOf, norm, type Names } from "../lookup";
import { familyOf } from "../treemap";
import { $, getJson, setAttr, setText, whenIdle } from "./lib";

const escape = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const SHOWN = 60;

export default function lookup(root: HTMLElement) {
  const input = $<HTMLInputElement>(root, "input");
  const count = $(root, ".look-count");
  const hits = $(root, ".look-hits");
  const tiles = [...root.querySelectorAll<HTMLButtonElement>("[data-family]")];
  /** A name, with what searching and the tiles want to know about it, each worked out once and kept. */
  type Entry = { name: string; kind: string; key: string; bare?: string; family?: string };
  let all: Entry[] = [];
  let state: "loading" | "ready" | "failed" = "loading";
  // The family whose tile is pressed, if any; typing a search clears it.
  let family: string | null = null;
  // The name as a search ranks it (normalized, without its tensor_ or functional_ prefix), and its family.
  // A broad search sorts thousands of names, and working these out at every comparison of the sort held a
  // phone for about 50 ms a keystroke; a tile press ran every family's pattern over all the methods.
  const bareOf = (n: Entry) => (n.bare ??= norm(n.name.replace(/^(tensor_|functional_)/, "")));
  const familyOfEntry = (n: Entry) => (n.family ??= familyOf(n.name));

  const list = (names: { name: string; kind: string }[], mark: (name: string) => string) =>
    (hits.innerHTML = names
      .slice(0, SHOWN)
      .map((n) => `<li><code>${mark(n.name)}</code><span>${n.kind}</span></li>`)
      .join(""));
  const litTiles = () => {
    for (const t of tiles) setAttr(t, "aria-pressed", String(t.dataset.family === family));
  };

  const run = () => {
    litTiles();
    // A pasted path such as torch.nn.functional.softmax or nn.Conv2d(...) searches on its last name.
    const q = norm(input.value.replace(/\(.*$/, "").split(".").filter(Boolean).at(-1) ?? "");
    if (state !== "ready") {
      // With nothing asked, the count is left as it is until the names arrive. At first that is the
      // sentence the build wrote, which is the one they bring, so the figure doesn't change size on mount.
      if (state === "loading" && !family && !q) return;
      count.textContent = state === "loading" ? "Loading the names…" : "The list of names didn't load. Reloading the page usually brings it back.";
      hits.innerHTML = "";
      return;
    }
    if (family) {
      // Exactly the methods the tile counted: the same rule sorted them at build time.
      const members = all.filter((n) => n.kind === KIND.methods && familyOfEntry(n) === family).sort((a, b) => a.name.localeCompare(b.name));
      count.textContent = `${fmt(members.length)} session methods in ${family}${members.length > SHOWN ? `, the first ${SHOWN} shown` : ""}. Type to search instead.`;
      list(members, escape);
      return;
    }
    if (!q) {
      setText(count, idle(all.length));
      setText(hits, "");
      return;
    }
    // Exact and prefix matches first, then the shortest names, which are usually the ones you meant. Each
    // match's rank is worked out once, before the sort, which then compares exactly as it would otherwise.
    const found = all
      .filter((n) => n.key.includes(q))
      .map((n) => {
        const bare = bareOf(n);
        return { n, rank: (bare === q ? 0 : bare.startsWith(q) ? 1 : 2) * 1000 + n.name.length };
      })
      .sort((a, b) => a.rank - b.rank || a.n.name.localeCompare(b.n.name))
      .map((r) => r.n);
    count.textContent = found.length
      ? `${fmt(found.length)} ${found.length === 1 ? "name" : "names"} match${found.length === 1 ? "es" : ""} “${input.value.trim()}”${found.length > SHOWN ? `, the first ${SHOWN} shown` : ""}.`
      : `Nothing matches “${input.value.trim()}”. Try a shorter piece of the name, like “norm” or “pool”.`;
    const mark = (name: string) => {
      const i = name.toLowerCase().replace(/_/g, "").indexOf(q);
      if (i < 0) return escape(name);
      // Map the match back onto the name with its underscores.
      let a = -1, b = -1, seen = 0;
      for (let j = 0; j < name.length; j++) {
        if (name[j] === "_") continue;
        if (seen === i) a = j;
        seen++;
        if (seen === i + q.length) { b = j + 1; break; }
      }
      return a < 0 || b < 0 ? escape(name) : `${escape(name.slice(0, a))}<mark>${escape(name.slice(a, b))}</mark>${escape(name.slice(b))}`;
    };
    list(found, mark);
  };

  getJson<Names>(config.names).then(
    (names) => {
      all = listOf(names);
      state = "ready";
      run();
      // The lists are sorted with localeCompare, and its first call sets up the browser's collator: about
      // 30 ms on a phone. That is done ahead, in idle time, so neither a scroll nor the first search or
      // tile press pays for it.
      whenIdle(() => "a".localeCompare("b"));
      // Likewise every method's family, so the first tile press finds them worked out already.
      whenIdle(() => {
        for (const n of all) if (n.kind === KIND.methods) familyOfEntry(n);
      });
    },
    () => {
      state = "failed";
      run();
    },
  );
  run();
  input.addEventListener("input", () => {
    family = null;
    run();
  });
  for (const b of root.querySelectorAll<HTMLButtonElement>("[data-try]"))
    b.addEventListener("click", () => {
      family = null;
      input.value = b.dataset.try!;
      run();
      input.focus();
    });
  // A tile keeps focus, so a keyboard user can move on to the next one; the list updates below. Pressing
  // the lit tile again lets it go.
  for (const t of tiles)
    t.addEventListener("click", () => {
      family = family === t.dataset.family ? null : t.dataset.family!;
      input.value = "";
      run();
    });
}

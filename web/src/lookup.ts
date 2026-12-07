/**
 * The lookup's list of names. The build counts it for the sentence the figure opens on, and the page
 * builds the same list from names.json to search, so the sentence it writes once the names arrive is the
 * one already there.
 */
import { fmt } from "./labs";

export interface Names {
  methods: string[];
  modules: string[];
  losses: string[];
  optimizers: string[];
  schedulers: string[];
}
export const KIND: Record<keyof Names, string> = { methods: "session method", modules: "module", losses: "loss", optimizers: "optimizer", schedulers: "scheduler" };
export const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");

/** Every name with its kind. A loss that is also found among the modules is listed once, as a loss. */
export const listOf = (names: Names) =>
  (Object.keys(KIND) as (keyof Names)[]).flatMap((k) =>
    names[k].filter((n) => k !== "modules" || !names.losses.includes(n)).map((name) => ({ name, kind: KIND[k], key: norm(name) })),
  );

/** What the count says with nothing typed and no family pressed. */
export const idle = (count: number) => `${fmt(count)} names. Type to search them, or press a family above.`;

/** How many names a list shows at most. */
export const SHOWN = 60;
/**
 * What the count says while a family or a search is on show. The page writes these; the build keeps room
 * for the longest under the count while one is on show (`sized` in parts.ts, `.fig-lookup` in home.css).
 */
export const COUNT_SAY = {
  loading: "Loading the names…",
  failed: "The list of names didn't load. Reloading the page usually brings it back.",
  family: (n: number, family: string) => `${fmt(n)} session methods in ${family}${n > SHOWN ? `, the first ${SHOWN} shown` : ""}. Type to search instead.`,
  found: (n: number, query: string) => `${fmt(n)} ${n === 1 ? "name" : "names"} match${n === 1 ? "es" : ""} “${query}”${n > SHOWN ? `, the first ${SHOWN} shown` : ""}.`,
  none: (query: string) => `Nothing matches “${query}”. Try a shorter piece of the name, like “norm” or “pool”.`,
};

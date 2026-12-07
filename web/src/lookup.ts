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

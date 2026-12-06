/** The downloads: the build's network until one is trained in this tab, then that one's own files. */
import type { DigitsRun } from "../labs";
import { latest } from "./digits";
import { $, $$ } from "./lib";

export default function weights(root: HTMLElement) {
  const urls: string[] = [];
  const kb = (bytes: number) => `${(Math.round(bytes / 102.4) / 10).toFixed(1)} KB`;
  const take = (run: DigitsRun) => {
    for (const u of urls.splice(0)) URL.revokeObjectURL(u);
    for (const kind of ["safetensors", "onnx"] as const) {
      const bin = atob(run[kind]);
      const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
      urls.push(url);
      $<HTMLAnchorElement>(root, `[data-file="${kind}"]`).href = url;
      $(root, `[data-out="${kind}-size"]`).textContent = kb(bytes.length);
    }
    for (const fp of $$(root, '[data-out="fp"]')) fp.textContent = run.fingerprint;
    root.setAttribute("data-trained", "");
  };
  if (latest.run) take(latest.run);
  document.addEventListener("ft:digits", (e) => take((e as CustomEvent<DigitsRun>).detail));
}

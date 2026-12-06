// Runs before the static assets: one canonical host, the right type for the engine, and long caching for
// the files whose names carry their content hash.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.frankentorch.com") {
      url.hostname = "frankentorch.com";
      return Response.redirect(url.href, 308);
    }
    const response = await env.ASSETS.fetch(request);
    // Everything under /assets/ is named by its content hash, so a copy never goes stale. Only a 200 and a
    // 304 are marked: a 404 there (a deploy still landing, say) must not be kept by browsers for a year, and a
    // 304's headers replace the kept copy's, so one without the mark would turn the copy back to revalidating.
    if (url.pathname.startsWith("/assets/") && (response.status === 200 || response.status === 304)) {
      // A 304 has no body, and the Response constructor refuses one for it.
      const kept = new Response(response.status === 304 ? null : response.body, response);
      kept.headers.set("Cache-Control", "public, max-age=31536000, immutable");
      // Streaming compilation needs application/wasm.
      if (url.pathname.endsWith(".wasm")) kept.headers.set("Content-Type", "application/wasm");
      return kept;
    }
    return response;
  },
};

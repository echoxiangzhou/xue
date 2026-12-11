/** Where the site and its data live, for everything that has to name an
 * absolute URL: the canonical and hreflang links, the social card, the
 * sitemap and the discovery files a crawler or an agent reads. Relative
 * paths elsewhere stay relative — a run directory can be served from either
 * origin — so these are the only places the production hostnames appear in
 * the frontend. */

export const SITE_ORIGIN = "http://10.16.202.38:8091";
export const SITE_NAME = "Weather";
export const REPO_URL = "";
/** The data root cited by discovery files. */
export const DATA_ORIGIN = "http://10.16.202.38:8091/data/";

/** The data root the shell reads pointers, manifests and stores from:
 * `VITE_DATA_BASE_URL` (the bucket, on a deploy build) else the site's own
 * `/data/`, root-absolute: a page sits up to three segments deep
 * (`/ja/showcase/<id>`). */
export function dataBaseUrl(): string {
  return import.meta.env.VITE_DATA_BASE_URL || "/data/";
}

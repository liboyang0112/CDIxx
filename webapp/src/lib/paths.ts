// Per-page repo + workpath-cookie logic (ported from main.js).
// SPA-friendly: each panel binds to its own page key via makePage() instead of
// deriving the page from the URL (all panels now live on react.html).
export type PageKey = 'index' | 'ptycho' | 'ssptycho' | 'multi_ptycho';

const REPO_MAP: Record<PageKey, string> = {
  index: 'images/CDI/',
  ssptycho: 'images/ssptycho/',
  ptycho: 'images/ptycho/',
  multi_ptycho: 'images/multi_ptycho/',
};
const COOKIE_MAP: Record<PageKey, string> = {
  index: 'cdiworkpath',
  ssptycho: 'ssptychoworkpath',
  ptycho: 'ptychoworkpath',
  multi_ptycho: 'multiptychoworkpath',
};

export function getCookie(name: string): string | null {
  const m = document.cookie.match(new RegExp('(^| )' + name + '=([^;]+)'));
  return m ? decodeURIComponent(m[2]) : null;
}

export function setCookie(name: string, value: string, days = 30): void {
  const exp = new Date(Date.now() + days * 864e5);
  document.cookie = `${name}=${encodeURIComponent(value)};expires=${exp.toUTCString()};path=/;SameSite=Lax`;
}

export function clearCookie(name: string): void {
  document.cookie = `${name}=;expires=Thu, 01 Jan 1970 00:00:00 GMT;path=/`;
}

// Bind a panel to its page: repo path prefix + workpath cookie.
// workpath is stored WITHOUT the repo prefix (matches main.js cookie semantics).
export function makePage(page: PageKey) {
  const repo = REPO_MAP[page];
  const cookieName = COOKIE_MAP[page];
  return {
    page,
    repo,
    cookieName,
    getWorkpath: (): string | null => getCookie(cookieName),
    setWorkpath: (wp: string): void => setCookie(cookieName, wp),
  };
}
// Per-page repo + workpath-cookie logic (ported from main.js).
const PAGE = (location.pathname.split('/').pop() || 'index.html').replace('.html', '');

const REPO_MAP: Record<string, string> = {
  index: 'images/CDI/',
  ssptycho: 'images/ssptycho/',
  ptycho: 'images/ptycho/',
  multi_ptycho: 'images/multi_ptycho/',
};
const COOKIE_MAP: Record<string, string> = {
  index: 'cdiworkpath',
  ssptycho: 'ssptychoworkpath',
  ptycho: 'ptychoworkpath',
  multi_ptycho: 'multiptychoworkpath',
};

export const page = PAGE;
export const repo = REPO_MAP[PAGE] ?? 'images/CDI/';
export const cookieName = COOKIE_MAP[PAGE] ?? 'cdiworkpath';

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

// workpath is stored WITHOUT the repo prefix (matches main.js cookie semantics).
export function getWorkpath(): string | null {
  return getCookie(cookieName);
}

export function setWorkpath(wp: string): void {
  setCookie(cookieName, wp);
}
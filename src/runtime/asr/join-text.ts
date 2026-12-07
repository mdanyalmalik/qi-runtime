// Joining the texts of consecutive windows of long audio.

/** Joins windows' texts: with a space, except where both sides are Chinese or Japanese (written without spaces). */
export function joinText(a: string, b: string): string {
  if (!a) return b;
  return CJK.test(a.slice(-1)) && CJK.test(b.slice(0, 1)) ? a + b : `${a} ${b}`;
}

const CJK = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\u3000-\u303f\uff01-\uff0f\uff1a-\uff20]/;

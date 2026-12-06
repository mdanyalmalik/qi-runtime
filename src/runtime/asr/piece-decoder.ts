// Text from SentencePiece-style token ids (Moonshine's and Parakeet's tokenizers): pieces joined, "▁" as a space,
// <0xNN> byte pieces as UTF-8 bytes, special tokens dropped. Decoding is all speech recognition needs from them.

export class PieceDecoder {
  private readonly pieces: string[] = [];
  private readonly special = new Set<number>();

  constructor(tokenizerJson: unknown) {
    const t = tokenizerJson as { model: { vocab: Record<string, number> | [string, number][] }; added_tokens?: { id: number; content: string; special: boolean }[] };
    const vocab = t.model.vocab;
    const entries: [string, number][] = Array.isArray(vocab) ? vocab.map(([piece], i) => [piece, i]) : Object.entries(vocab);
    for (const [piece, id] of entries) this.pieces[id] = piece;
    for (const a of t.added_tokens ?? []) {
      this.pieces[a.id] = a.content;
      if (a.special) this.special.add(a.id);
    }
  }

  decode(ids: readonly number[]): string {
    const bytes: number[] = [];
    const encoder = new TextEncoder();
    for (const id of ids) {
      if (this.special.has(id)) continue;
      const piece = this.pieces[id];
      if (piece === undefined) continue;
      const byte = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece);
      if (byte) bytes.push(parseInt(byte[1]!, 16));
      else bytes.push(...encoder.encode(piece.replaceAll('▁', ' ')));
    }
    return new TextDecoder().decode(new Uint8Array(bytes)).trim();
  }
}

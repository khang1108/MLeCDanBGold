/**
 * Composer `E#:` draft parsing.
 *
 * A draft that begins with explicit `E1: … E2: …` blocks is an operator-written
 * event list; anything else is free text sent to `/hypothesis`. The `E#` labels
 * only delimit blocks: event order is draft order.
 */

const EVENT_HEADER_REGEX = /^E([1-9]\d*):[ \t]*(.*)$/gm;

/**
 * Extract event patches from an explicit E#: block.
 *
 * @param {string} text - Composer input text
 * @returns {Array<{ event_id: string, instruction: string }>}
 */
export const extractEventPatches = (text) => {
  const normalized = (text || '').trim();
  const headerRegex = new RegExp(EVENT_HEADER_REGEX.source, EVENT_HEADER_REGEX.flags);
  const headers = [];
  let match;
  while ((match = headerRegex.exec(normalized)) !== null) {
    headers.push({
      index: match.index,
      fullMatch: match[0],
      eventId: `E${match[1]}`,
      afterColon: match[2],
    });
  }

  const patches = [];
  for (let i = 0; i < headers.length; i += 1) {
    const h = headers[i];
    const nextStart = i + 1 < headers.length ? headers[i + 1].index : normalized.length;
    const instruction = (
      h.afterColon + normalized.slice(h.index + h.fullMatch.length, nextStart)
    ).trim();
    patches.push({ event_id: h.eventId, instruction });
  }
  return patches;
};

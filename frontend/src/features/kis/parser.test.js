import { extractEventPatches } from './parser';

describe('extractEventPatches', () => {
  test('splits explicit E#: blocks in draft order', () => {
    expect(extractEventPatches('E1: woman enters\nE2: woman talks')).toEqual([
      { event_id: 'E1', instruction: 'woman enters' },
      { event_id: 'E2', instruction: 'woman talks' },
    ]);
  });

  test('keeps continuation lines with their block', () => {
    expect(extractEventPatches('E1: a chef\nwearing black\nE2: takes a plate')).toEqual([
      { event_id: 'E1', instruction: 'a chef\nwearing black' },
      { event_id: 'E2', instruction: 'takes a plate' },
    ]);
  });

  test('returns no patches for free text', () => {
    expect(extractEventPatches('woman enters, talks, then leaves')).toEqual([]);
    expect(extractEventPatches('')).toEqual([]);
  });

  test('ignores malformed prefixes such as E0:', () => {
    expect(extractEventPatches('E0: invalid event')).toEqual([]);
  });
});

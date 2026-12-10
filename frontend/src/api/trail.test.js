import { decodeTrail, TRAIL_STATUS_MESSAGES } from './trail';

beforeEach(() => { global.fetch = jest.fn(); });

const respond = (status, body) => global.fetch.mockResolvedValueOnce({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: () => null },
  json: async () => body,
});

it('sends only non-empty constraint rows', async () => {
  respond(200, { status: 'ok', path: null, alternatives: [] });
  await decodeTrail({
    snapshotId: 's', videoId: 'v', anchors: [null, 'v/2000'],
    exclusions: [[], []], rejectedFrames: [['v/1000'], []], focusEvent: 0,
  });
  expect(JSON.parse(global.fetch.mock.calls[0][1].body)).toEqual({
    snapshot_id: 's', video_id: 'v', anchors: [null, 'v/2000'], rejected_frames: [['v/1000'], []], focus_event: 0,
  });
});
it('rejects unknown statuses', async () => {
  respond(200, { status: 'exhausted', path: null, alternatives: [] });
  await expect(decodeTrail({ snapshotId: 's', videoId: 'v', anchors: [null] })).rejects.toThrow(/invalid response/);
});
it('has a message for every refusal', () => {
  ['contradictory_conditions', 'no_indexed_frames', 'no_valid_path'].forEach((s) => expect(TRAIL_STATUS_MESSAGES[s]).toBeTruthy());
});

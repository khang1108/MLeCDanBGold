import { getHealth } from './health';
import * as client from './client';

jest.mock('./client');

describe('health API', () => {
  afterEach(() => {
    jest.clearAllMocks();
  });

  test('calls /health endpoint successfully', async () => {
    const mockHealth = { status: 'ok', collection: 'v3c', videos: 12, snapshots: 0, dres: true };
    client.requestJson.mockResolvedValueOnce(mockHealth);

    const result = await getHealth();
    expect(client.requestJson).toHaveBeenCalledWith('/health', { signal: undefined });
    expect(result).toEqual(mockHealth);
  });
});

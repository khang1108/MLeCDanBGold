import { act, renderHook } from '@testing-library/react';
import { getHealth } from '../../../api/health';
import { useHealthCheck } from './useHealthCheck';

jest.mock('../../../api/health');

describe('useHealthCheck', () => {
  afterEach(() => {
    jest.clearAllMocks();
    jest.restoreAllMocks();
  });

  test('checks once on mount without starting a polling interval', async () => {
    const setIntervalSpy = jest.spyOn(global, 'setInterval');
    getHealth.mockResolvedValueOnce({ status: 'ok', collection: 'v3c', videos: 3, dres: false });

    const { result } = renderHook(() => useHealthCheck());

    await act(async () => {});

    expect(result.current.isHealthy).toBe(true);
    expect(getHealth).toHaveBeenCalledTimes(1);
    expect(setIntervalSpy).not.toHaveBeenCalled();
  });

  test('does not call a backend without status ok healthy', async () => {
    getHealth.mockResolvedValueOnce({ status: 'degraded' });

    const { result } = renderHook(() => useHealthCheck());
    await act(async () => {});

    expect(result.current.isHealthy).toBe(false);
  });

  test('an unreachable backend is unhealthy', async () => {
    getHealth.mockRejectedValueOnce(new Error('Could not reach the backend'));

    const { result } = renderHook(() => useHealthCheck());
    await act(async () => {});

    expect(result.current.isHealthy).toBe(false);
    expect(result.current.healthData).toBeNull();
  });
});

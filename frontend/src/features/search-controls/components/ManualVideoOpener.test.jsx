import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import ManualVideoOpener from './ManualVideoOpener';

describe('ManualVideoOpener', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test('validates inputs before submission', () => {
    render(<ManualVideoOpener onOpenFrame={jest.fn()} />);

    fireEvent.click(screen.getByRole('button', { name: 'Open in viewer' }));
    expect(screen.getByRole('alert').textContent).toContain('Enter a video_id.');

    fireEvent.change(screen.getByLabelText('video_id'), { target: { value: 'V001' } });
    fireEvent.click(screen.getByRole('button', { name: 'Open in viewer' }));
    expect(screen.getByRole('alert').textContent).toContain('timestamp_ms must be a non-negative base-10 integer.');

    fireEvent.change(screen.getByLabelText('timestamp_ms'), { target: { value: '-5' } });
    fireEvent.click(screen.getByRole('button', { name: 'Open in viewer' }));
    expect(screen.getByRole('alert').textContent).toContain('timestamp_ms must be a non-negative base-10 integer.');
  });

  test('opens canonical moment and calls onOpenFrame with modal data', async () => {
    const handleOpenFrame = jest.fn();
    render(<ManualVideoOpener onOpenFrame={handleOpenFrame} />);

    fireEvent.change(screen.getByLabelText('video_id'), { target: { value: 'V001' } });
    fireEvent.change(screen.getByLabelText('timestamp_ms'), { target: { value: '12000' } });
    fireEvent.click(screen.getByRole('button', { name: 'Open in viewer' }));

    await waitFor(() => {
      expect(handleOpenFrame).toHaveBeenCalledWith({
        frame: { video_id: 'V001', timestamp_ms: 12000, frame_id: 'V001/12000' },
        initialTimestampMs: 12000,
      });
    });
  });

});

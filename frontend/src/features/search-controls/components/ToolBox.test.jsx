import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import ToolBox from './ToolBox';

const renderToolBox = (props) => render(<ToolBox {...props} />);

describe('ToolBox component', () => {
  test('renders an inline Top paths number input without stepper controls, presets, or a slider', () => {
    const setTopK = jest.fn();
    renderToolBox({ topK: 20, setTopK });

    expect(screen.getByText('Top paths')).toBeTruthy();
    expect(screen.queryByRole('slider')).toBeNull();

    const numberInput = screen.getByLabelText(/top paths value/i);
    expect(numberInput).toBeTruthy();
    expect(numberInput.value).toBe('20');
    expect(numberInput.max).toBe('');
    expect(screen.queryByRole('button', { name: '10' })).toBeNull();
    expect(screen.queryByRole('button', { name: '20' })).toBeNull();
    expect(screen.queryByRole('button', { name: '50' })).toBeNull();
    expect(screen.queryByRole('button', { name: '100' })).toBeNull();
    expect(screen.queryByRole('button', { name: /increase top-k/i })).toBeNull();
    expect(screen.queryByRole('button', { name: /decrease top-k/i })).toBeNull();
    expect(numberInput.closest('.toolbox-top-k-row')).toBeTruthy();
  });

  test('allows typing a custom value in direct input mode', () => {
    const setTopK = jest.fn();
    renderToolBox({ topK: 20, setTopK });

    const numberInput = screen.getByLabelText(/top paths value/i);
    fireEvent.change(numberInput, { target: { value: '10000' } });
    expect(setTopK).toHaveBeenCalledWith(10000);

    // Press Enter to commit
    fireEvent.keyDown(numberInput, { key: 'Enter', code: 'Enter' });
    expect(setTopK).toHaveBeenCalledWith(10000);
  });

  test('does not render Dense or BM25 retrieval source switches', () => {
    renderToolBox({ topK: 20, setTopK: jest.fn() });

    expect(screen.queryByRole('switch')).toBeNull();
    expect(screen.queryByText(/retrieval sources/i)).toBeNull();
  });

  test('does not render the retired submission files panel in the Query sidebar', () => {
    renderToolBox({ topK: 20, setTopK: jest.fn() });

    expect(screen.queryByRole('region', { name: 'Shared submission files' })).toBeNull();
    expect(screen.queryByText('No Query Files')).toBeNull();
  });

  test('does not render a shared answer workspace panel', () => {
    renderToolBox({ topK: 20, setTopK: jest.fn() });

    expect(screen.queryByRole('region', { name: /answer workspace/i })).toBeNull();
  });

  test('shows a disabled refresh and a connect hint when no participant is connected', () => {
    renderToolBox({ topK: 20, setTopK: jest.fn() });

    expect(screen.getByRole('status', { name: 'Current DRES task' }).textContent).toBe('Connect VBS to load the task');
    expect(screen.getByRole('button', { name: 'Refresh' }).disabled).toBe(true);
    expect(screen.queryByRole('combobox')).toBeNull();
  });

  test('shows the current task read-only and refreshes it on request', () => {
    const onRefreshTask = jest.fn();
    renderToolBox({
      topK: 20,
      setTopK: jest.fn(),
      connectedUserId: 'team-a',
      currentTask: { evaluationId: 'eval-1', name: 'kis-1', taskGroup: 'KIS', taskType: 'KIS-V', duration: 300 },
      onRefreshTask,
    });

    expect(screen.getByRole('status', { name: 'Current DRES task' }).textContent).toBe('Task: kis-1 (KIS/KIS-V)');
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(onRefreshTask).toHaveBeenCalledTimes(1);
  });

  test('shows "No active task" when DRES runs no task', () => {
    renderToolBox({
      topK: 20,
      setTopK: jest.fn(),
      connectedUserId: 'team-a',
      taskError: 'no active task',
      onRefreshTask: jest.fn(),
    });

    expect(screen.getByRole('status', { name: 'Current DRES task' }).textContent).toBe('No active task');
  });

  test('renders frame size buttons and calls setGridSize on click', () => {
    const setGridSize = jest.fn();
    renderToolBox({
      topK: 20,
      setTopK: jest.fn(),
      gridSize: 'normal',
      setGridSize,
    });

    const compactBtn = screen.getByRole('button', { name: /compact/i });
    const normalBtn = screen.getByRole('button', { name: /normal/i });
    const largeBtn = screen.getByRole('button', { name: /large/i });

    expect(normalBtn.getAttribute('aria-pressed')).toBe('true');
    expect(compactBtn.getAttribute('aria-pressed')).toBe('false');

    fireEvent.click(largeBtn);
    expect(setGridSize).toHaveBeenCalledWith('large');

    fireEvent.click(compactBtn);
    expect(setGridSize).toHaveBeenCalledWith('compact');
  });

});


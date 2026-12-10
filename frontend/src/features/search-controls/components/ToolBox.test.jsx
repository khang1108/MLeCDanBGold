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

  test('renders disabled task selector when VBS participant is not connected', () => {
    renderToolBox({ topK: 20, setTopK: jest.fn() });

    const taskSelect = screen.getByLabelText(/select evaluation task/i);
    expect(taskSelect).toBeTruthy();
    expect(taskSelect.disabled).toBe(true);
    expect(screen.getByText('Connect VBS to load tasks')).toBeTruthy();
  });

  test('renders task options and triggers setSelectedTask on user selection', () => {
    const setSelectedTask = jest.fn();
    const mockEvaluations = [
      {
        id: 'eval-1',
        name: 'Evaluation 1',
        status: 'ACTIVE',
        taskTemplates: [
          { name: 'task-1', taskGroup: 'KIS', taskType: 'Textual Known Item Search', duration: 300 },
          { name: 'task-2', taskGroup: 'KIS', taskType: 'Textual Known Item Search', duration: 300 },
        ],
      },
    ];

    renderToolBox({
      topK: 20,
      setTopK: jest.fn(),
      connectedUserId: 'team-a',
      evaluations: mockEvaluations,
      selectedTask: {
        evaluationId: 'eval-1',
        evaluationName: 'Evaluation 1',
        taskName: 'task-1',
        taskGroup: 'KIS',
        taskType: 'Textual Known Item Search',
        duration: 300,
      },
      setSelectedTask,
    });

    const taskSelect = screen.getByLabelText(/select evaluation task/i);
    expect(taskSelect.disabled).toBe(false);
    expect(taskSelect.value).toBe('eval-1:task-1');

    fireEvent.change(taskSelect, { target: { value: 'eval-1:task-2' } });
    expect(setSelectedTask).toHaveBeenCalledWith({
      evaluationId: 'eval-1',
      evaluationName: 'Evaluation 1',
      taskName: 'task-2',
      taskGroup: 'KIS',
      taskType: 'Textual Known Item Search',
      duration: 300,
    });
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


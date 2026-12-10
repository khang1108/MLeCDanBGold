import React, { useEffect, useId, useState } from "react";
import { useVbsSession } from "../../vbs/contexts/VbsSessionContext";
import ManualVideoOpener from "./ManualVideoOpener";
/** Number of ranked DP paths `/search` returns when the operator has not changed it. */
export const DEFAULT_TOP_PATHS = 20;
const TOP_K_MIN = 1;
const NOOP = () => {};
const NO_ACTIVE_TASK_LABEL = 'No active task';

/**
 * User-tunable search controls: number of returned paths (`top_paths`), frame
 * card size, the current DRES task (read-only, with refresh) and the manual
 * video opener.
 */
const ToolBox = ({
  topK,
  setTopK,
  currentTask: propCurrentTask,
  taskError: propTaskError,
  onRefreshTask: propOnRefreshTask,
  connectedUserId: propConnectedUserId,
  gridSize = 'normal',
  setGridSize = NOOP,
  onOpenFrame,
}) => {
  const vbsSession = useVbsSession();
  const connectedUserId = propConnectedUserId ?? vbsSession.connectedUserId ?? '';
  const currentTask = propCurrentTask ?? vbsSession.currentTask ?? null;
  const taskError = propTaskError ?? vbsSession.taskError ?? '';
  const refreshTask = propOnRefreshTask ?? vbsSession.refreshTask ?? NOOP;

  const topKInputId = useId();
  const [topKText, setTopKText] = useState(String(topK));

  useEffect(() => {
    setTopKText(String(topK));
  }, [topK]);

  const commitTopKValue = (val) => {
    let num = parseInt(val, 10);
    if (Number.isNaN(num)) {
      num = topK || DEFAULT_TOP_PATHS;
    }
    const normalized = Math.max(TOP_K_MIN, num);
    setTopK(normalized);
    setTopKText(String(normalized));
  };

  const handleTopKTextChange = (e) => {
    const val = e.target.value;
    setTopKText(val);
    const num = parseInt(val, 10);
    if (!Number.isNaN(num) && num >= TOP_K_MIN) {
      setTopK(num);
    }
  };

  const handleTopKKeyDown = (e) => {
    if (e.key === "Enter") {
      commitTopKValue(topKText);
      e.target.blur();
    }
  };

  const handleTopKBlur = () => {
    commitTopKValue(topKText);
  };

  return (
    <div className="toolbox-stack">
      <aside className="toolbox-sidebar">
        <div className="toolbox-section">
          <div className="toolbox-label-row toolbox-top-k-row">
            <label htmlFor={topKInputId} className="toolbox-label">
              Top paths
            </label>
          <input
            id={topKInputId}
            type="number"
            min={TOP_K_MIN}
            value={topKText}
            onChange={handleTopKTextChange}
            onKeyDown={handleTopKKeyDown}
            onBlur={handleTopKBlur}
            className="toolbox-number-input toolbox-top-k-input"
            placeholder={String(DEFAULT_TOP_PATHS)}
            aria-label="Top paths value"
          />
        </div>
      </div>

      <div className="toolbox-section toolbox-grid-size-section">
        <div className="toolbox-label-row toolbox-grid-size-row">
          <span className="toolbox-label">Frame Size</span>
        </div>
        <div className="toolbox-segmented-group" role="group" aria-label="Frame size selection">
          <button
            type="button"
            className={`toolbox-segment-btn ${gridSize === 'compact' ? 'active' : ''}`}
            onClick={() => setGridSize?.('compact')}
            aria-pressed={gridSize === 'compact'}
            title="Compact frame cards (180px)"
          >
            Compact
          </button>
          <button
            type="button"
            className={`toolbox-segment-btn ${gridSize === 'normal' ? 'active' : ''}`}
            onClick={() => setGridSize?.('normal')}
            aria-pressed={gridSize === 'normal'}
            title="Normal frame cards (270px)"
          >
            Normal
          </button>
          <button
            type="button"
            className={`toolbox-segment-btn ${gridSize === 'large' ? 'active' : ''}`}
            onClick={() => setGridSize?.('large')}
            aria-pressed={gridSize === 'large'}
            title="Large frame cards (360px)"
          >
            Large
          </button>
        </div>
      </div>

      <div className="toolbox-section toolbox-task-section">
        <div className="toolbox-label-row toolbox-task-row">
          <span className="toolbox-label" role="status" aria-label="Current DRES task" title={taskError || undefined}>
            {!connectedUserId
              ? 'Connect VBS to load the task'
              : currentTask
                ? `Task: ${currentTask.name} (${currentTask.taskGroup}/${currentTask.taskType})`
                : NO_ACTIVE_TASK_LABEL}
          </span>
          <button
            type="button"
            className="toolbox-segment-btn"
            onClick={() => refreshTask()}
            disabled={!connectedUserId}
            title="Ask DRES for the task it is running now"
          >
            Refresh
          </button>
        </div>
      </div>

      <ManualVideoOpener onOpenFrame={onOpenFrame} />
      </aside>
    </div>
  );
};

export default ToolBox;

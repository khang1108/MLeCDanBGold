/** Application shell composed from modular feature components. */
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AppHeader } from './features/header';
import { ImageModal } from './features/frames';
import { SearchWorkspace } from './features/search';
import { useHealthCheck } from './features/health';
import { VbsSessionProvider, useVbsSession } from './features/vbs/contexts/VbsSessionContext';
import { SubmissionDialog, useDirectSubmission } from './features/submission';
import { useEventTrail } from './features/event-trail';
import { DEFAULT_TOP_PATHS } from './features/search-controls/components/ToolBox';

const AppShell = ({
  connectedUserId,
  draftUserId,
  invalidateSession,
  currentTask,
}) => {
  // Selection: { frame: {frame_id, video_id, timestamp_ms, eventText}, query, trailContext }
  // from a result card, or { frame, initialTimestampMs } from the manual opener.
  const [selectedFrame, setSelectedFrame] = useState(null);
  const [activeQuery, setActiveQuery] = useState('');
  const [modalQuery, setModalQuery] = useState('');
  const [topK, setTopK] = useState(DEFAULT_TOP_PATHS);
  const userIdInputRef = useRef(null);
  const queryInputRef = useRef(null);
  const { isHealthy, healthData } = useHealthCheck();
  const submission = useDirectSubmission({
    userId: connectedUserId,
    currentTask,
    onSessionRejected: invalidateSession,
  });
  // Frame cards and the inspector report `{ videoId, startMs }`; a KIS answer is one instant.
  const openSubmissionDialog = submission.open;
  const openSubmission = useCallback(
    ({ videoId, startMs } = {}) => openSubmissionDialog({ video_id: videoId, timestamp_ms: startMs }),
    [openSubmissionDialog],
  );

  const trail = useEventTrail();
  const trailClose = trail.close;
  const snapshotId = selectedFrame?.trailContext?.snapshotId;
  const videoId = selectedFrame?.trailContext?.videoId;
  useEffect(() => { trailClose(); }, [snapshotId, videoId, trailClose]);

  const handleQueryFrameClick = (selection) => {
    setSelectedFrame(selection);
    const targetQuery = selection?.query || selection?.frame?.eventText;
    setModalQuery(targetQuery || activeQuery);
  };

  useEffect(() => {
    const handleGlobalKeyDown = (event) => {
      // Ctrl + I -> Focus User ID input in header
      if (
        event.ctrlKey &&
        !event.altKey &&
        !event.metaKey &&
        (event.key.toLowerCase() === 'i' || event.code === 'KeyI')
      ) {
        event.preventDefault();
        event.stopPropagation();
        if (userIdInputRef.current) {
          userIdInputRef.current.focus();
          userIdInputRef.current.select?.();
        }
        return;
      }
    };

    window.addEventListener('keydown', handleGlobalKeyDown, true);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown, true);
  }, []);

  return (
    <div className="app-wrapper">
      <AppHeader
        isHealthy={isHealthy}
        healthData={healthData}
        userIdInputRef={userIdInputRef}
      />
      {!connectedUserId && (
        <p className="submission-connect-hint" role="status">
          Connect a VBS participant before submitting answers.
        </p>
      )}

      <main className="app-container adhoc-app">
        <div className="workspace-panel">
          <SearchWorkspace
            isActive={true}
            onOpenSubmission={connectedUserId ? openSubmission : undefined}
            userId={connectedUserId}
            topK={topK}
            setTopK={setTopK}
            onFrameClick={handleQueryFrameClick}
            onQueryChange={setActiveQuery}
            queryInputRef={queryInputRef}
            onSessionRejected={invalidateSession}
          />
        </div>
      </main>

      {selectedFrame && (
        <ImageModal
          frame={selectedFrame.frame}
          events={selectedFrame.trailContext?.events || []}
          query={modalQuery}
          initialTimestampMs={selectedFrame.initialTimestampMs}
          trailContext={selectedFrame.trailContext}
          eventTrail={{ ...trail, context: trail.context || selectedFrame.trailContext }}
          onOpenSubmission={connectedUserId ? openSubmission : undefined}
          onClose={() => { trail.close(); setSelectedFrame(null); }}
        />
      )}
      {submission.dialog && (
        <SubmissionDialog
          key={submission.dialog.id}
          task={submission.dialog.task}
          videoId={submission.dialog.videoId}
          videoIdLocked={submission.dialog.videoIdLocked}
          initialTimestampMs={submission.dialog.timestampMs}
          outcome={submission.dialog.outcome}
          errorMessage={submission.dialog.error}
          isSubmitting={submission.dialog.submitting}
          onSubmit={submission.submit}
          onClose={submission.close}
        />
      )}
      {submission.openError && <div className="submission-open-error" role="alert">{submission.openError}</div>}
    </div>
  );
};

const AppContent = () => {
  const {
    connectedUserId,
    draftUserId,
    invalidateSession,
    currentTask,
  } = useVbsSession();
  return (
    <AppShell
      connectedUserId={connectedUserId}
      draftUserId={draftUserId}
      invalidateSession={invalidateSession}
      currentTask={currentTask}
    />
  );
};

const App = () => <VbsSessionProvider><AppContent /></VbsSessionProvider>;

export default App;

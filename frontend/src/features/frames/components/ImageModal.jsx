import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import FrameMetadata from "./FrameMetadata";
import VideoTimeline from "./VideoTimeline";
import EventTrailPanel from "../../event-trail/components/EventTrailPanel";
import EventRail from "../../event-trail/components/EventRail";
import {
  displayVideoId,
  getStreamVideoUrl,
} from "../videoSource";
import { frameUrl, listVideoFrames, nearestFrame } from "../../../api/media";

const MILLISECONDS_PER_SECOND = 1000;
/** Event focused when the explorer opens if the clicked frame is not on the path. */
const FIRST_EVENT_INDEX = 0;

// The player page endpoint returns HTML, so the inspector uses the raw MP4
// stream and seeks native media time to the selected canonical timestamp.
const ImageModal = ({
  frame = {},
  events = [],
  initialTimestampMs,
  query,
  onClose,
  eventTrail,
  trailContext,
  onOpenSubmission,
  isSubmissionOpening = false,
}) => {
  const modalCardRef = React.useRef(null);
  const videoRef = React.useRef(null);
  const [frames, setFrames] = useState([]);
  const [videoError, setVideoError] = useState(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const targetTime = useMemo(
    () => {
      const trailTimestamp = eventTrail?.result?.path?.timestamps_ms?.[eventTrail.focusedEvent ?? 0];
      if (Number.isFinite(trailTimestamp)) return trailTimestamp / MILLISECONDS_PER_SECOND;
      const requestedTimestamp = Number(initialTimestampMs);
      const timestampMs = Number.isInteger(requestedTimestamp) && requestedTimestamp >= 0
        ? requestedTimestamp
        : Number(frame.timestamp_ms);
      return Number.isInteger(timestampMs) && timestampMs >= 0
        ? timestampMs / MILLISECONDS_PER_SECOND
        : null;
    },
    [frame.timestamp_ms, initialTimestampMs, eventTrail?.result?.path, eventTrail?.focusedEvent],
  );
  const streamUrl = useMemo(
    () => getStreamVideoUrl(frame.video_id, frame.timestamp_ms),
    [frame.timestamp_ms, frame.video_id],
  );
  const [playbackTime, setPlaybackTime] = useState(targetTime);
  const [activeFrameId, setActiveFrameId] = useState(frame.frame_id);

  // Open the trail focused on the clicked frame's event, so the explorer shows
  // that event's alternatives from a real decode instead of an empty list.
  const openExplorer = () => {
    const context = trailContext || eventTrail.context;
    const clicked = context?.path?.frame_ids?.indexOf(frame.frame_id) ?? -1;
    eventTrail.open(context);
    eventTrail.focusEvent?.(clicked >= 0 ? clicked : FIRST_EVENT_INDEX);
  };
  const [isTheaterMode, setIsTheaterMode] = useState(false);
  const [fitMode, setFitMode] = useState('contain'); // 'contain' | 'cover'
  const [isFullscreen, setIsFullscreen] = useState(false);
  const viewerColumnRef = useRef(null);
  const videoLabel = displayVideoId(frame.video_id);

  useEffect(() => {
    const controller = new AbortController();
    setFrames([]);
    if (frame.video_id) {
      listVideoFrames(frame.video_id, { signal: controller.signal })
        .then((timeline) => { if (!controller.signal.aborted) setFrames(timeline); })
        .catch(() => { if (!controller.signal.aborted) setFrames([]); });
    }
    return () => controller.abort();
  }, [frame.video_id]);

  const toggleTheater = useCallback(() => {
    setIsTheaterMode((prev) => !prev);
  }, []);

  const toggleFitMode = useCallback(() => {
    setFitMode((prev) => (prev === 'contain' ? 'cover' : 'contain'));
  }, []);

  const toggleFullscreen = useCallback(() => {
    const el = viewerColumnRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      el.requestFullscreen?.().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', handleFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', handleFullscreenChange);
  }, []);

  useEffect(() => {
    setPlaybackTime(targetTime);
    setActiveFrameId(frame.frame_id);
    setVideoError(null);
    setVideoDuration(0);
  }, [streamUrl, targetTime, frame.frame_id]);

  useEffect(() => {
    const closeOnEscape = (event) => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", closeOnEscape);
    modalCardRef.current?.focus();
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  const updatePlaybackTime = useCallback((sourceTime) => {
    const value = Number(sourceTime);
    if (Number.isFinite(value) && value >= 0) {
      setPlaybackTime(value);
    }
  }, []);

  const handleVideoLoadedMetadata = useCallback((event) => {
    const video = event.currentTarget;
    const duration = Number(video.duration);
    setVideoDuration(Number.isFinite(duration) && duration > 0 ? duration : 0);
    if (targetTime === null) return;

    const seekTime = Number.isFinite(duration) && duration >= 0
      ? Math.min(targetTime, duration)
      : targetTime;
    video.currentTime = seekTime;
    updatePlaybackTime(seekTime);
  }, [targetTime, updatePlaybackTime]);



  const handleVideoTimeUpdate = useCallback((event) => {
    updatePlaybackTime(event.currentTarget.currentTime);
  }, [updatePlaybackTime]);

  const handleVideoSeek = useCallback((nextTime) => {
    const video = videoRef.current;
    if (!video || !Number.isFinite(nextTime)) return;
    video.currentTime = nextTime;
    updatePlaybackTime(nextTime);
  }, [updatePlaybackTime]);

  const effectiveTrailEvents = eventTrail?.context?.events || trailContext?.events || events;
  const selectedEvent = Number.isInteger(eventTrail?.focusedEvent) ? eventTrail.focusedEvent : 0;
  const eventLabel = eventTrail?.result ? `E${selectedEvent + 1}` : frame.eventLabel || frame.event_label;
  const selectedText = effectiveTrailEvents[selectedEvent];
  const displayQuery = eventTrail?.result
    ? (typeof selectedText === 'string' ? selectedText : selectedText?.text || '')
    : frame.eventText || frame.event_text || query || '';

  useEffect(() => {
    const path = eventTrail?.result?.path;
    const timestampMs = path?.timestamps_ms?.[selectedEvent];
    if (!Number.isFinite(timestampMs)) return;
    setActiveFrameId(path.frame_ids[selectedEvent]);
    handleVideoSeek(timestampMs / MILLISECONDS_PER_SECOND);
  }, [eventTrail?.result?.path, selectedEvent, handleVideoSeek]);

  const handleUse = useCallback((i) => {
    const currentTime = videoRef.current?.currentTime ?? playbackTime ?? 0;
    const resolved = nearestFrame(frames, Math.max(0, Math.round(currentTime * MILLISECONDS_PER_SECOND)));
    if (resolved) eventTrail?.useFrame?.(i, resolved.frame_id);
  }, [eventTrail, frames, playbackTime]);

  const handleSubmitFromTrail = useCallback((i) => {
    const path = eventTrail?.result?.path;
    const timestampMs = path?.timestamps_ms?.[i];
    if (!Number.isFinite(timestampMs)) return;
    onOpenSubmission?.({ videoId: path.video_id, startMs: timestampMs, endMs: timestampMs });
  }, [eventTrail?.result?.path, onOpenSubmission]);

  const currentTimestampMs = useMemo(() => {
    const video = videoRef.current;
    const currentTime = Number.isFinite(video?.currentTime)
      ? video.currentTime
      : playbackTime;
    return Number.isFinite(currentTime) && currentTime >= 0
      ? Math.round(currentTime * MILLISECONDS_PER_SECOND)
      : (Number.isFinite(frame.timestamp_ms) ? frame.timestamp_ms : 0);
  }, [playbackTime, frame.timestamp_ms]);

  const handleDirectSubmit = useCallback(() => {
    if (typeof onOpenSubmission !== 'function') return;
    const video = videoRef.current;
    const currentTime = Number.isFinite(video?.currentTime)
      ? video.currentTime
      : playbackTime;
    const timestampMs = Number.isFinite(currentTime) && currentTime >= 0
      ? Math.round(currentTime * MILLISECONDS_PER_SECOND)
      : (Number.isFinite(frame.timestamp_ms) ? frame.timestamp_ms : 0);
    const videoId = typeof frame.video_id === 'string' ? frame.video_id.trim() : '';

    if (!videoId) return;

    onOpenSubmission({
      videoId,
      startMs: timestampMs,
      endMs: timestampMs,
    });
  }, [frame.video_id, frame.timestamp_ms, onOpenSubmission, playbackTime]);

  const canSubmitFrame = typeof onOpenSubmission === 'function'
    && typeof frame.video_id === 'string'
    && frame.video_id.trim().length > 0;

  const [centerIndicator, setCenterIndicator] = useState(null);
  const [seekIndicator, setSeekIndicator] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isIdle, setIsIdle] = useState(false);
  const idleTimerRef = useRef(null);

  const handleUserActivity = useCallback(() => {
    setIsIdle(false);
    if (idleTimerRef.current) clearTimeout(idleTimerRef.current);
    if (isPlaying) {
      idleTimerRef.current = setTimeout(() => {
        setIsIdle(true);
      }, 2500);
    }
  }, [isPlaying]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return undefined;
    const syncPlaying = () => {
      const playing = !video.paused && !video.ended;
      setIsPlaying(playing);
      if (!playing) setIsIdle(false);
    };
    video.addEventListener('play', syncPlaying);
    video.addEventListener('pause', syncPlaying);
    video.addEventListener('ended', syncPlaying);
    return () => {
      video.removeEventListener('play', syncPlaying);
      video.removeEventListener('pause', syncPlaying);
      video.removeEventListener('ended', syncPlaying);
      if (idleTimerRef.current) clearTimeout(idleTimerRef.current);
    };
  }, []);

  const togglePlayback = useCallback(() => {
    const video = videoRef.current;
    if (!video) return;

    if (video.paused || video.ended) {
      setCenterIndicator({ type: 'play', key: Date.now() });
      setIsPlaying(true);
      const playPromise = video.play?.();
      if (playPromise && typeof playPromise.catch === 'function') {
        playPromise.catch(() => undefined);
      }
    } else {
      video.pause?.();
      setCenterIndicator({ type: 'pause', key: Date.now() });
      setIsPlaying(false);
      setIsIdle(false);
    }
  }, []);

  const seekBy = useCallback((offsetSeconds) => {
    const video = videoRef.current;
    if (!video || !Number.isFinite(video.currentTime)) return;
    const duration = Number(video.duration);
    const maximum = Number.isFinite(duration) && duration >= 0 ? duration : Infinity;
    const nextTime = Math.min(Math.max(video.currentTime + offsetSeconds, 0), maximum);
    video.currentTime = nextTime;
    updatePlaybackTime(nextTime);

    if (Math.abs(offsetSeconds) >= 4) {
      setSeekIndicator({
        text: `${Math.abs(Math.round(offsetSeconds))}s`,
        direction: offsetSeconds > 0 ? 'right' : 'left',
        key: Date.now(),
      });
    }
  }, [updatePlaybackTime]);

  const handleModalKeyDown = useCallback((event) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      onClose();
      return;
    }

    const targetTag = event.target?.tagName;
    if (['BUTTON', 'INPUT', 'TEXTAREA', 'SELECT'].includes(targetTag)) return;

    const key = event.key.toLowerCase();

    if (event.key === ' ' || event.key === 'Spacebar' || key === 'k') {
      event.preventDefault();
      togglePlayback();
    } else if (key === 'j') {
      event.preventDefault();
      seekBy(-10);
    } else if (key === 'l') {
      event.preventDefault();
      seekBy(10);
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault();
      seekBy(-5);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      seekBy(5);
    } else if (event.key === ',') {
      event.preventDefault();
      seekBy(-0.04);
    } else if (event.key === '.') {
      event.preventDefault();
      seekBy(0.04);
    } else if (!event.ctrlKey && !event.altKey && !event.metaKey && /^[0-9]$/.test(event.key)) {
      event.preventDefault();
      const video = videoRef.current;
      if (video && Number.isFinite(video.duration) && video.duration > 0) {
        const pct = Number(event.key) / 10;
        const nextTime = pct * video.duration;
        video.currentTime = nextTime;
        updatePlaybackTime(nextTime);
      }
    } else if (key === 'm') {
      event.preventDefault();
      const video = videoRef.current;
      if (video) video.muted = !video.muted;
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      const video = videoRef.current;
      if (video) {
        video.volume = Math.min(1, Math.round((video.volume + 0.1) * 10) / 10);
        video.muted = false;
      }
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      const video = videoRef.current;
      if (video) {
        video.volume = Math.max(0, Math.round((video.volume - 0.1) * 10) / 10);
      }
    } else if (event.key === '<') {
      event.preventDefault();
      const video = videoRef.current;
      if (video) {
        const speeds = [0.5, 0.75, 1, 1.25, 1.5, 2];
        const idx = speeds.indexOf(video.playbackRate);
        const nextIdx = Math.max(0, (idx === -1 ? 2 : idx) - 1);
        video.playbackRate = speeds[nextIdx];
      }
    } else if (event.key === '>') {
      event.preventDefault();
      const video = videoRef.current;
      if (video) {
        const speeds = [0.5, 0.75, 1, 1.25, 1.5, 2];
        const idx = speeds.indexOf(video.playbackRate);
        const nextIdx = Math.min(speeds.length - 1, (idx === -1 ? 2 : idx) + 1);
        video.playbackRate = speeds[nextIdx];
      }
    } else if (key === 't' || key === 'e') {
      event.preventDefault();
      toggleTheater();
    } else if (key === 'f') {
      event.preventDefault();
      toggleFullscreen();
    } else if (key === 'c') {
      event.preventDefault();
      toggleFitMode();
    }
  }, [onClose, seekBy, togglePlayback, toggleTheater, toggleFullscreen, toggleFitMode, updatePlaybackTime]);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-frame-stack" onClick={(event) => event.stopPropagation()}>
        <div
          ref={modalCardRef}
          className={`modal-card split-layout ${isTheaterMode ? 'is-theater-mode' : ''}`}
          onKeyDown={handleModalKeyDown}
          tabIndex={-1}
        >
          <div className="modal-main-stage">
            <div
              ref={viewerColumnRef}
              className={`modal-viewer-column ${isTheaterMode ? 'is-theater' : ''} fit-${fitMode}`}
            >
              {/* Floating Top Control Bar */}
              <div className="modal-viewer-top-bar">
                <div className="modal-viewer-top-left">
                  <span className="modal-viewer-badge">
                    #{activeFrameId || frame.frame_id}
                  </span>
                </div>
                <div className="modal-viewer-top-right">
                  {isTheaterMode && (
                    <>
                      {canSubmitFrame && !eventTrail?.result && (
                        <button
                          type="button"
                          className="modal-viewer-action-btn submit-btn"
                          onClick={handleDirectSubmit}
                          disabled={isSubmissionOpening}
                          aria-label="Submit this keyframe"
                        >
                          ↗ Submit
                        </button>
                      )}
                    </>
                  )}
                  <button
                    type="button"
                    className={`modal-viewer-icon-btn ${fitMode === 'cover' ? 'active' : ''}`}
                    onClick={toggleFitMode}
                    title={fitMode === 'contain' ? "Fill frame (eliminate black borders) [C]" : "Fit entire video/frame [C]"}
                    aria-label={fitMode === 'contain' ? "Fill frame" : "Fit frame"}
                  >
                    {fitMode === 'cover' ? '⤢ Fit' : '⇲ Fill'}
                  </button>
                  <button
                    type="button"
                    className={`modal-viewer-icon-btn ${isTheaterMode ? 'active' : ''}`}
                    onClick={toggleTheater}
                    title={isTheaterMode ? "Standard view [T]" : "Expand player / Theater mode [T]"}
                    aria-label={isTheaterMode ? "Exit theater mode" : "Expand player"}
                  >
                    {isTheaterMode ? '⤡ Standard' : '⤢ Expand'}
                  </button>
                  <button
                    type="button"
                    className="modal-viewer-icon-btn"
                    onClick={toggleFullscreen}
                    title={isFullscreen ? "Exit fullscreen [F]" : "Fullscreen [F]"}
                    aria-label={isFullscreen ? "Exit viewer fullscreen" : "Viewer fullscreen"}
                  >
                    ⛶
                  </button>
                  {isTheaterMode && (
                    <button
                      type="button"
                      className="modal-viewer-icon-btn modal-viewer-close-btn"
                      onClick={onClose}
                      title="Close modal [Esc]"
                      aria-label="Close modal"
                    >
                      ×
                    </button>
                  )}
                </div>
              </div>

              {isTheaterMode && (
                <button
                  type="button"
                  className="modal-restore-inspector-btn"
                  onClick={toggleTheater}
                  title="Restore Inspector [T]"
                  aria-label="Restore inspector"
                >
                  ◂ Inspector
                </button>
              )}

              {streamUrl && targetTime !== null && !videoError ? (
                <div
                  className={`modal-video-shell ${isIdle && isPlaying ? 'is-idle' : ''}`}
                  onMouseMove={handleUserActivity}
                  onMouseEnter={handleUserActivity}
                >
                  <video
                    ref={videoRef}
                    className={`modal-viewer-video fit-${fitMode}`}
                    src={streamUrl}
                    autoPlay
                    muted
                    preload="metadata"
                    playsInline
                    aria-label={`Video for ${videoLabel}`}
                    onLoadedMetadata={handleVideoLoadedMetadata}
                    onTimeUpdate={handleVideoTimeUpdate}
                    onError={() => setVideoError('The MP4 stream could not be loaded or decoded.')}
                    onClick={togglePlayback}
                    onDoubleClick={toggleTheater}
                  />

                  {/* YouTube Center Play/Pause Ripple Indicator */}
                  {centerIndicator && (
                    <div
                      key={centerIndicator.key}
                      className="modal-video-center-indicator"
                      aria-hidden="true"
                    >
                      {centerIndicator.type === 'play' ? '▶' : '⏸'}
                    </div>
                  )}

                  {/* YouTube Seek Pill Indicator */}
                  {seekIndicator && (
                    <div
                      key={seekIndicator.key}
                      className={`modal-video-seek-indicator ${seekIndicator.direction}`}
                      aria-hidden="true"
                    >
                      {seekIndicator.direction === 'left' ? '◀◀ ' : ''}
                      <span>{seekIndicator.text}</span>
                      {seekIndicator.direction === 'right' ? ' ▶▶' : ''}
                    </div>
                  )}
                  <VideoTimeline
                    frames={frames}
                    videoRef={videoRef}
                    currentTime={playbackTime}
                    duration={videoDuration}
                    onSeek={handleVideoSeek}
                    onTogglePlayback={togglePlayback}
                    onSubmit={canSubmitFrame && !eventTrail?.result ? handleDirectSubmit : undefined}
                    isSubmitting={isSubmissionOpening}
                    onToggleTheater={toggleTheater}
                    isTheaterMode={isTheaterMode}
                    onToggleFitMode={toggleFitMode}
                    fitMode={fitMode}
                  />
                </div>
              ) : videoError && frameUrl(activeFrameId || frame.frame_id) ? (
                <div className="modal-fallback-viewer" onDoubleClick={toggleTheater}>
                  <img
                    src={frameUrl(activeFrameId || frame.frame_id)}
                    alt={`Frame ${activeFrameId || frame.frame_id}`}
                    className={`modal-viewer-fallback-image fit-${fitMode}`}
                  />
                  <div className="modal-video-fallback-notice">
                    <span>
                      Video stream unavailable &bull; Showing keyframe preview #{activeFrameId || frame.frame_id}
                      {Number.isFinite(playbackTime) && ` (${playbackTime.toFixed(1)}s)`}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="frame-image-placeholder">
                  <p>
                    Video playback is unavailable. {videoError || (
                      targetTime === null
                        ? 'The backend response is missing timestamp_ms.'
                        : 'The backend response is missing a canonical video_id.'
                    )}
                  </p>
                </div>
              )}
            </div>
            <div className={`modal-inspector-column ${eventTrail?.result ? 'trail-active' : 'kis-mode'}`}>
              <div className="inspector-header">
                <div className="inspector-header-top">
                  <span className="inspector-title">
                    {eventTrail?.result ? 'Hypothesis Explorer' : 'Frame Inspector'}
                  </span>
                  <button
                    type="button"
                    className="inspector-close-btn"
                    onClick={onClose}
                    aria-label="Close popup"
                  >
                    ×
                  </button>
                </div>
                {!eventTrail?.result && (
                  (eventTrail?.context && typeof eventTrail?.open === 'function') ||
                  canSubmitFrame
                ) && (
                  <div className="inspector-header-actions">
                    {eventTrail?.context && !eventTrail?.result && typeof eventTrail?.open === 'function' && (
                      <button
                        type="button"
                        className="btn-trail-row-start inspector-action-btn"
                        onClick={openExplorer}
                        disabled={eventTrail.pending}
                        title="Explore timeline alignment with Hypothesis Explorer"
                        aria-label="Explore"
                      >
                        Explore
                      </button>
                    )}
                    {canSubmitFrame && !eventTrail?.result && (
                      <button
                        type="button"
                        className="frame-submit-button inspector-header-submit-btn inspector-action-btn"
                        disabled={isSubmissionOpening}
                        onClick={handleDirectSubmit}
                        aria-label="Submit this frame to DRES"
                        title={`Submit ${frame.video_id} at ${currentTimestampMs} ms to DRES`}
                      >
                        <span className="submit-arrow-icon" aria-hidden="true">↗</span>
                        <span>Submit</span>
                      </button>
                    )}
                  </div>
                )}
              </div>
              {displayQuery?.trim() && (
                <div className="modal-query-context" role="status" aria-label="Current query" title={displayQuery.trim()}>
                  {eventLabel && (
                    <span className="frame-event-badge">{eventLabel}</span>
                  )}
                  <span className="query-context-label">Query:</span>
                  <p className="modal-query-text">{displayQuery.trim()}</p>
                </div>
              )}
              {eventTrail?.result ? (
                <div className="inspector-content">
                  {frames.length === 0 && <p role="status">No keyframe near this time</p>}
                  <EventTrailPanel
                    {...eventTrail}
                    onUse={frames.length ? handleUse : undefined}
                    onSubmit={onOpenSubmission ? handleSubmitFromTrail : undefined}
                    onExitTrail={eventTrail.close}
                    hideRail
                  />
                </div>
              ) : (
                <div className="inspector-content">
                  {eventTrail?.error && (
                    <div className="modal-trail-error-banner" role="alert">
                      <span>{eventTrail.error}</span>
                    </div>
                  )}
                  <FrameMetadata frame={frame} playbackTime={playbackTime} />
                </div>
              )}
            </div>
          </div>
          {eventTrail?.result && (
            <div className="modal-bottom-trail-rail" data-testid="modal-bottom-trail-rail">
              <EventRail
                events={effectiveTrailEvents}
                path={eventTrail.result.path}
                anchored={eventTrail.anchored}
                rejected={eventTrail.rejected}
                focusedEvent={selectedEvent}
                onSelectEvent={eventTrail.focusEvent}
                horizontal
              />
            </div>
          )}

        </div>
      </div>
    </div>
  );
};

export default ImageModal;

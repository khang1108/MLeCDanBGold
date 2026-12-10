import React from "react";
import FrameCard from "./FrameCard";
import GifLoaderOverlay from "../../search/components/GifLoaderOverlay";
import HcmusWatermarkBadge from "./HcmusWatermarkBadge";

const SCORE_DECIMALS = 3;
const MS_PER_SECOND = 1000;
const LATENCY_DECIMALS = 2;

export const formatLatencySeconds = (val) => {
  if (typeof val !== 'number' || !Number.isFinite(val)) return '';
  return (val / MS_PER_SECOND).toFixed(LATENCY_DECIMALS) + 's';
};

const eventTextAt = (events, index) => {
  const item = events?.[index];
  return typeof item === 'string' ? item : (item?.text || null);
};

/**
 * Ranked `/search` paths, one row per path: rank, `video_id`, score and one
 * card per event (`frame_ids[i]` at `timestamps_ms[i]`). Also owns the loading,
 * error and empty states. Trail controls live in the inspector modal, not here.
 */
const FramesBox = ({
  paths = [],
  isLoading,
  error,
  latencyMs,
  events = [],
  onOpenFrame,
  onOpenSubmission,
  isSubmissionOpening = false,
  gridSize = 'normal',
}) => {
  const hasSearched = latencyMs !== null || error !== null;
  const hasLatency = latencyMs !== null && latencyMs !== undefined;

  return (
    <section className="frames-container">
      {error && (
        <div className="error-alert" role="alert">
          <div className="error-details">
            <h4 className="error-title">Search Connection Error</h4>
            <p className="error-message">{error}</p>
          </div>
        </div>
      )}
      {!error && (!isLoading || paths.length > 0) && hasLatency && (
        <div className="latency-banner">
          <div className="latency-summary">
            Found <span className="latency-highlight">{paths.length}</span>{" "}
            paths in{" "}
            <span className="latency-highlight">{formatLatencySeconds(latencyMs)}</span>
          </div>
        </div>
      )}
      <div className="frames-scroll-region">
        {(paths.length > 0 || !error) &&
          (paths.length ? (
            <div className={`frames-grid size-${gridSize}`}>
              {paths.map((path, index) => {
                const rank = index + 1;
                const frameIds = Array.isArray(path.frame_ids) ? path.frame_ids : [];
                return (
                  <div
                    key={`${path.video_id}:${rank}`}
                    className="frames-result-row"
                    data-testid="path-row"
                  >
                    <div className="frames-row-header">
                      <span className="frames-row-rank">#{rank}</span>{" "}
                      <span className="frames-row-video" title={path.video_id}>{path.video_id}</span>{" "}
                      {Number.isFinite(path.score) && (
                        <span className="frames-row-score">{path.score.toFixed(SCORE_DECIMALS)}</span>
                      )}
                    </div>
                    <div className="frames-row-track">
                      {frameIds.map((frameId, eventIndex) => {
                        const eventFrame = {
                          frame_id: frameId,
                          video_id: path.video_id,
                          timestamp_ms: path.timestamps_ms?.[eventIndex],
                          eventText: eventTextAt(events, eventIndex),
                        };
                        return (
                          <FrameCard
                            key={`${eventIndex}:${frameId}`}
                            frame={eventFrame}
                            eventLabel={`E${eventIndex + 1}`}
                            onOpenSubmission={onOpenSubmission}
                            isSubmissionOpening={isSubmissionOpening}
                            onClick={() => onOpenFrame?.(path, eventIndex)}
                          />
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : isLoading ? (
            <GifLoaderOverlay isVisible={true} />
          ) : (
            <div className={`frames-empty-state ${!hasSearched ? 'frames-empty-copyright' : ''}`}>
              {hasSearched ? (
                <>
                  <p className="body-md frames-empty-text">
                    No frames found matching your query
                  </p>
                  <p className="caption frames-empty-subtext">
                    Try adjusting your search terms or lowering the similarity threshold.
                  </p>
                </>
              ) : (
                <HcmusWatermarkBadge />
              )}
            </div>
          ))}
      </div>
    </section>
  );
};

export default FramesBox;

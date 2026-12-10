import React from 'react';

/**
 * Present one local event (`{ id, text, images: [{ id, dataUrl }] }`) with its
 * reference-image thumbnails and scoped actions.
 */
const EventCard = ({
  event,
  onEdit,
  onAddImage,
  onRemoveImage,
  onSelect,
  isSelected = false,
  disabled = false,
}) => {
  if (!event) return null;

  const images = event.images || [];

  return (
    <article
      className={`kis-event-card ${isSelected ? 'kis-event-card-selected' : ''}`}
      data-testid={`kis-event-card-${event.id}`}
      onClick={() => onSelect?.(event.id)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onSelect?.(event.id);
        }
      }}
    >
      <div className="kis-event-card-header">
        <span className="kis-event-id-badge">{event.id}</span>
        {event.text && <span className="kis-event-text">{event.text}</span>}
      </div>

      {images.length > 0 && (
        <div className="kis-event-images">
          {images.map((img) => {
            return (
              <div key={img.id} className="kis-event-image-item">
                <img
                  src={img.dataUrl}
                  alt={`Reference ${img.id}`}
                  className="kis-event-thumbnail"
                />
                <button
                  type="button"
                  className="kis-event-remove-image-btn"
                  aria-label={`Remove image ${img.id}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onRemoveImage?.(event.id, img.id);
                  }}
                  disabled={disabled}
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>
      )}

      <div className="kis-event-actions">
        <button
          type="button"
          className="kis-event-edit-btn"
          onClick={(e) => {
            e.stopPropagation();
            onEdit?.(event.id);
          }}
          disabled={disabled}
          aria-label={`Edit ${event.id}`}
        >
          <span className="kis-btn-icon" aria-hidden="true">✎</span>
          <span>Edit</span>
        </button>
        <button
          type="button"
          className="kis-event-add-image-btn"
          onClick={(e) => {
            e.stopPropagation();
            onAddImage?.(event.id);
          }}
          disabled={disabled}
          aria-label={`Add image to ${event.id}`}
        >
          <span className="kis-btn-icon" aria-hidden="true">+</span>
          <span>Add image</span>
        </button>
      </div>
    </article>
  );
};

export default EventCard;

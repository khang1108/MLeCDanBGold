import React from 'react';
import EventCard from './EventCard';

/**
 * Render the local event list as interactive cards; order is array order.
 */
const EventList = ({
  events = [],
  onEdit,
  onAddImage,
  onRemoveImage,
  onSelectContext,
  selectedEventId = null,
  disabled = false,
}) => {
  if (!Array.isArray(events) || events.length === 0) return null;

  return (
    <div className="kis-event-list" data-testid="kis-event-list" aria-label="Event sequence">
      {events.map((event) => (
        <EventCard
          key={event.id}
          event={event}
          onEdit={onEdit}
          onAddImage={onAddImage}
          onRemoveImage={onRemoveImage}
          onSelect={onSelectContext}
          isSelected={selectedEventId === event.id}
          disabled={disabled}
        />
      ))}
    </div>
  );
};

export default EventList;

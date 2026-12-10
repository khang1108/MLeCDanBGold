import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";
import FramesBox from "./FramesBox";

jest.mock("./FrameCard", () => ({ frame, eventLabel, onClick }) => (
  <button type="button" data-testid="frame-card" onClick={onClick}>
    {`${eventLabel} ${frame.frame_id} ${frame.timestamp_ms} ${frame.eventText || ''}`.trim()}
  </button>
));

const PATHS = [
  { video_id: "V01", score: 0.91234, frame_ids: ["V01/1000", "V01/5000"], timestamps_ms: [1000, 5000] },
  { video_id: "V01", score: 0.5, frame_ids: ["V01/1000", "V01/9000"], timestamps_ms: [1000, 9000] },
];

test("renders one row per path with rank, video id, score and a card per event", () => {
  const consoleError = jest.spyOn(console, "error").mockImplementation(() => {});

  render(
    <FramesBox paths={PATHS} events={["a door opens", "a dog runs"]} isLoading={false} error={null} latencyMs={1} />,
  );

  expect(screen.getAllByTestId("path-row")).toHaveLength(2);
  expect(screen.getAllByTestId("frame-card")).toHaveLength(4);
  expect(screen.getByText("#1")).toBeTruthy();
  expect(screen.getByText("#2")).toBeTruthy();
  expect(screen.getByText("0.912")).toBeTruthy();
  expect(screen.getAllByText("E2 V01/5000 5000 a dog runs")).toHaveLength(1);
  expect(consoleError.mock.calls.flat().join(" ")).not.toContain("same key");
  consoleError.mockRestore();
});

test("clicking a card opens that path at its event index", () => {
  const onOpenFrame = jest.fn();
  render(
    <FramesBox paths={PATHS} isLoading={false} error={null} latencyMs={1} onOpenFrame={onOpenFrame} />,
  );

  fireEvent.click(screen.getByText("E2 V01/9000 9000"));
  expect(onOpenFrame).toHaveBeenCalledWith(PATHS[1], 1);
});

test("rounds the measured latency to seconds", () => {
  render(<FramesBox paths={PATHS} isLoading={false} error={null} latencyMs={62.713} />);

  expect(screen.getByText("0.06s")).toBeTruthy();
});

test("does not render trail Explorer, Undo or Exit controls in the grid", () => {
  render(<FramesBox paths={PATHS} isLoading={false} error={null} latencyMs={1} />);

  expect(screen.queryByRole("button", { name: /explorer/i })).toBeNull();
  expect(screen.queryByRole("button", { name: /undo/i })).toBeNull();
});

test("renders GifLoaderOverlay when isLoading is true and paths is empty", () => {
  render(<FramesBox paths={[]} isLoading={true} error={null} latencyMs={null} />);

  expect(screen.getByTestId("gif-loader")).toBeTruthy();
  expect(screen.queryByTestId("hcmus-copyright-badge")).toBeNull();
});

test("renders copyright empty state when not loading and no search has occurred", () => {
  render(<FramesBox paths={[]} isLoading={false} error={null} latencyMs={null} />);

  expect(screen.getByTestId("hcmus-copyright-badge")).toBeTruthy();
  expect(screen.getByRole("heading", { name: /MLeCDanBGold/ })).toBeTruthy();
  expect(screen.queryByTestId("gif-loader")).toBeNull();
});

test("renders no-frames empty state when not loading and search returned empty", () => {
  render(<FramesBox paths={[]} isLoading={false} error={null} latencyMs={100} />);

  expect(screen.getByText("No frames found matching your query")).toBeTruthy();
  expect(screen.queryByTestId("gif-loader")).toBeNull();
});

test("renders the search error", () => {
  render(<FramesBox paths={[]} isLoading={false} error="snapshot_not_found" latencyMs={null} />);

  expect(screen.getByRole("alert").textContent).toContain("snapshot_not_found");
});

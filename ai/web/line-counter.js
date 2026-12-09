/**
 * Lightweight centroid tracker and virtual-line counter.
 * Coordinates are pixels in the same source-frame coordinate space.
 * This is a baseline for controlled conveyor scenes, not a production MOT system.
 */

function centerOf(box) {
  return {
    x: box.x + box.width / 2,
    y: box.y + box.height / 2,
  };
}

function signedSide(point, line) {
  const dx = line.x2 - line.x1;
  const dy = line.y2 - line.y1;
  return dx * (point.y - line.y1) - dy * (point.x - line.x1);
}

export class RadiatorLineCounter {
  constructor({
    line,
    maxDistance = 90,
    maxMissedFrames = 8,
    minConfidence = 0.35,
    direction = "negative-to-positive",
  }) {
    if (!line || ![line.x1, line.y1, line.x2, line.y2].every(Number.isFinite)) {
      throw new TypeError("A line with finite x1,y1,x2,y2 coordinates is required.");
    }
    if (line.x1 === line.x2 && line.y1 === line.y2) {
      throw new TypeError("Counting line must have non-zero length.");
    }
    if (!(maxDistance > 0) || !(maxMissedFrames >= 0)) {
      throw new TypeError("maxDistance must be positive and maxMissedFrames non-negative.");
    }
    if (!["negative-to-positive", "positive-to-negative", "both"].includes(direction)) {
      throw new TypeError("Unsupported crossing direction.");
    }
    this.line = { ...line };
    this.maxDistance = maxDistance;
    this.maxMissedFrames = maxMissedFrames;
    this.minConfidence = minConfidence;
    this.direction = direction;
    this.tracks = new Map();
    this.nextId = 1;
    this.total = 0;
  }

  update(detections = []) {
    const valid = detections
      .filter(d => d && Number.isFinite(d.x) && Number.isFinite(d.y)
        && Number.isFinite(d.width) && Number.isFinite(d.height)
        && d.width > 0 && d.height > 0
        && Number.isFinite(d.score) && d.score >= this.minConfidence)
      .map(d => ({ detection: d, center: centerOf(d) }));

    const candidates = [];
    for (const [id, track] of this.tracks) {
      for (let index = 0; index < valid.length; index++) {
        const point = valid[index].center;
        const distance = Math.hypot(point.x - track.center.x, point.y - track.center.y);
        if (distance <= this.maxDistance) candidates.push({ id, index, distance });
      }
    }
    candidates.sort((a, b) => a.distance - b.distance);

    const matchedTracks = new Set();
    const matchedDetections = new Set();
    const matches = [];
    for (const candidate of candidates) {
      if (matchedTracks.has(candidate.id) || matchedDetections.has(candidate.index)) continue;
      matchedTracks.add(candidate.id);
      matchedDetections.add(candidate.index);
      matches.push(candidate);
    }

    const events = [];
    for (const match of matches) {
      const track = this.tracks.get(match.id);
      const previousSide = signedSide(track.center, this.line);
      const current = valid[match.index];
      const currentSide = signedSide(current.center, this.line);
      if (!track.counted && this.crossed(previousSide, currentSide)) {
        track.counted = true;
        this.total += 1;
        events.push({ type: "radiator_counted", trackId: match.id, total: this.total });
      }
      track.previousCenter = track.center;
      track.center = current.center;
      track.box = current.detection;
      track.score = current.detection.score;
      track.missed = 0;
      track.age += 1;
    }

    for (const [id, track] of this.tracks) {
      if (!matchedTracks.has(id)) track.missed += 1;
      if (track.missed > this.maxMissedFrames) this.tracks.delete(id);
    }

    for (let index = 0; index < valid.length; index++) {
      if (matchedDetections.has(index)) continue;
      const item = valid[index];
      const id = this.nextId++;
      this.tracks.set(id, {
        id,
        center: item.center,
        previousCenter: null,
        box: item.detection,
        score: item.detection.score,
        missed: 0,
        age: 1,
        counted: false,
      });
    }

    return {
      total: this.total,
      activeTracks: [...this.tracks.values()].map(track => ({
        id: track.id,
        box: track.box,
        counted: track.counted,
        missed: track.missed,
      })),
      events,
    };
  }

  crossed(previousSide, currentSide) {
    if (previousSide === 0 || currentSide === 0) return false;
    const negToPos = previousSide < 0 && currentSide > 0;
    const posToNeg = previousSide > 0 && currentSide < 0;
    if (this.direction === "both") return negToPos || posToNeg;
    return this.direction === "negative-to-positive" ? negToPos : posToNeg;
  }

  reset() {
    this.tracks.clear();
    this.nextId = 1;
    this.total = 0;
  }
}

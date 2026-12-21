using System.Collections.Generic;
using UnityEngine;

namespace PbsLifeguarding.Unity
{
    public enum PbsEventPhase
    {
        TrackOnly,
        PreEvent,
        ActiveEvent,
        PostEvent
    }

    public struct PbsGazeHit
    {
        public string trackId;
        public string trackLabel;
        public string eventId;
        public string canonicalLabel;
        public PbsEventPhase phase;
        public Rect uvRect;
    }

    public static class PbsEyeTrackingQuery
    {
        /// <summary>
        /// Evaluates which tracked AOIs (and linked canonical events) contain a
        /// participant's gaze UV coordinate on the virtual video screen.
        /// </summary>
        public static List<PbsGazeHit> EvaluateGaze(
            PbsAnnotationPackage package,
            Vector2 gazeUv,
            double videoTimeS,
            float paddingUv = 0.02f)
        {
            var hits = new List<PbsGazeHit>();
            if (package == null || package.tracks == null)
            {
                return hits;
            }

            var eventsByTrack = new Dictionary<string, PbsEvent>();
            if (package.events != null)
            {
                foreach (PbsEvent ev in package.events)
                {
                    if (!string.IsNullOrEmpty(ev.track_id) && !eventsByTrack.ContainsKey(ev.track_id))
                    {
                        eventsByTrack[ev.track_id] = ev;
                    }
                }
            }

            foreach (PbsTrack track in package.tracks)
            {
                if (!PbsTrackInterpolator.TryGetUvRectAtTime(track, videoTimeS, out Rect rect))
                {
                    continue;
                }

                Rect padded = new Rect(
                    rect.x - paddingUv,
                    rect.y - paddingUv,
                    rect.width + (2f * paddingUv),
                    rect.height + (2f * paddingUv)
                );

                if (!padded.Contains(gazeUv))
                {
                    continue;
                }

                PbsEventPhase phase = PbsEventPhase.TrackOnly;
                string eventId = "";
                string canonicalLabel = "";

                if (eventsByTrack.TryGetValue(track.track_id, out PbsEvent linkedEvent))
                {
                    eventId = linkedEvent.event_id;
                    canonicalLabel = linkedEvent.canonical_label;
                    if (videoTimeS < linkedEvent.start_time_s)
                    {
                        phase = PbsEventPhase.PreEvent;
                    }
                    else if (videoTimeS <= linkedEvent.end_time_s)
                    {
                        phase = PbsEventPhase.ActiveEvent;
                    }
                    else
                    {
                        phase = PbsEventPhase.PostEvent;
                    }
                }

                hits.Add(new PbsGazeHit
                {
                    trackId = track.track_id,
                    trackLabel = track.label,
                    eventId = eventId,
                    canonicalLabel = canonicalLabel,
                    phase = phase,
                    uvRect = rect
                });
            }

            return hits;
        }
    }
}

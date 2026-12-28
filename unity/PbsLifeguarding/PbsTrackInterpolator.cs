using System.Collections.Generic;
using UnityEngine;

namespace PbsLifeguarding.Unity
{
    public static class PbsTrackInterpolator
    {
        /// <summary>
        /// Binary-searches keyframes by VideoPlayer.time and linearly interpolates
        /// the bounding box in Unity bottom-left UV coordinates.
        /// </summary>
        public static bool TryGetUvRectAtTime(
            PbsTrack track,
            double videoTimeS,
            out Rect uvRect)
        {
            uvRect = Rect.zero;
            if (track == null || track.keyframes == null || track.keyframes.Count == 0)
            {
                return false;
            }

            List<PbsTrackKeyframe> kfs = track.keyframes;
            const double BoundaryEpsilonS = 0.05;
            int lastIdx = kfs.Count - 1;
            if (videoTimeS < kfs[0].t - BoundaryEpsilonS || videoTimeS > kfs[lastIdx].t + BoundaryEpsilonS)
            {
                return false;
            }
            if (videoTimeS <= kfs[0].t)
            {
                if (!kfs[0].visible) return false;
                uvRect = kfs[0].ToUnityUvRect();
                return true;
            }

            if (videoTimeS >= kfs[lastIdx].t)
            {
                if (!kfs[lastIdx].visible) return false;
                uvRect = kfs[lastIdx].ToUnityUvRect();
                return true;
            }

            int lo = 0;
            int hi = lastIdx;
            while (lo <= hi)
            {
                int mid = lo + ((hi - lo) / 2);
                if (kfs[mid].t < videoTimeS)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            int right = Mathf.Clamp(lo, 1, lastIdx);
            int left = right - 1;
            PbsTrackKeyframe a = kfs[left];
            PbsTrackKeyframe b = kfs[right];
            if (!a.visible && !b.visible)
            {
                return false;
            }

            float span = Mathf.Max(0.0001f, b.t - a.t);
            float alpha = Mathf.Clamp01((float)((videoTimeS - a.t) / span));
            Rect ra = a.ToUnityUvRect();
            Rect rb = b.ToUnityUvRect();

            uvRect = new Rect(
                Mathf.Lerp(ra.x, rb.x, alpha),
                Mathf.Lerp(ra.y, rb.y, alpha),
                Mathf.Lerp(ra.width, rb.width, alpha),
                Mathf.Lerp(ra.height, rb.height, alpha)
            );
            return true;
        }
    }
}

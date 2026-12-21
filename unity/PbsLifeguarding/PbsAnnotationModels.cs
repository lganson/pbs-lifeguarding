using System;
using System.Collections.Generic;
using UnityEngine;

namespace PbsLifeguarding.Unity
{
    [Serializable]
    public class PbsAnnotationPackage
    {
        public string schema_version = "1.0.0";
        public PbsVideoInfo video = new PbsVideoInfo();
        public PbsStudyMetrics study_metrics = new PbsStudyMetrics();
        public List<PbsTrack> tracks = new List<PbsTrack>();
        public List<PbsEvent> events = new List<PbsEvent>();
    }

    [Serializable]
    public class PbsVideoInfo
    {
        public string filename = "";
        public string sha256 = "";
        public int width;
        public int height;
        public float fps;
        public int frame_count;
        public float duration_s;
        public string coordinate_origin = "top_left";
    }

    [Serializable]
    public class PbsStudyMetrics
    {
        public int num_experts;
        public float krippendorff_alpha;
        public float bin_size_s = 2.0f;
    }

    [Serializable]
    public class PbsTrackKeyframe
    {
        public int frame;
        public float t;
        // Normalized [x, y, w, h] in top-left video coordinates.
        public float[] bbox = new float[4];
        public bool visible = true;

        /// <summary>
        /// Converts top-left normalized [x, y, w, h] into Unity bottom-left UV space (0..1).
        /// </summary>
        public Rect ToUnityUvRect()
        {
            if (bbox == null || bbox.Length < 4)
            {
                return Rect.zero;
            }

            float x = Mathf.Clamp01(bbox[0]);
            float yTopLeft = Mathf.Clamp01(bbox[1]);
            float w = Mathf.Clamp01(bbox[2]);
            float h = Mathf.Clamp01(bbox[3]);
            float uvY = Mathf.Clamp01(1.0f - (yTopLeft + h));
            return new Rect(x, uvY, w, h);
        }
    }

    [Serializable]
    public class PbsTrack
    {
        public string track_id = "";
        public string label = "";
        public string seed_source = "";
        public string tracker_model = "";
        public List<PbsTrackKeyframe> keyframes = new List<PbsTrackKeyframe>();
    }

    [Serializable]
    public class PbsEventAgreement
    {
        public int expert_count;
        public int total_experts;
        public float score;
    }

    [Serializable]
    public class PbsEventMention
    {
        public string expert_id = "";
        public float t;
        public string text = "";
        public float[] click;
    }

    [Serializable]
    public class PbsEvent
    {
        public string event_id = "";
        public string track_id = "";
        public string canonical_label = "";
        public string category = "";
        public float start_time_s;
        public float end_time_s;
        public bool is_locked;
        public PbsEventAgreement agreement = new PbsEventAgreement();
        public List<PbsEventMention> mentions = new List<PbsEventMention>();
    }
}

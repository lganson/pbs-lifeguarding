# Unity Integration Reference (`PbsLifeguarding.Unity`)

Standalone C# scripts for loading `.pbs.json` (schema `1.0.0`) or unpacked `.pbsv` bundles in Unity VR experiments (ready to drop into `lganson/pbs-unity-processing-tools`).

## Files
- `PbsAnnotationModels.cs`: `[Serializable]` data models matching `.pbs.json` v1.0.0 and `ToUnityUvRect()` to convert `top_left` normalized `[x, y, w, h]` into Unity bottom-left UV coordinates (`uvY = 1f - (y + h)`).
- `PbsTrackInterpolator.cs`: Binary-searches `keyframes` by `VideoPlayer.time` and linearly interpolates bounding-box `Rect`s.
- `PbsEyeTrackingQuery.cs`: Given a participant's gaze UV `(u, v)` on the video quad/canvas and current `VideoPlayer.time`, returns hit `Track`s and whether their linked `CanonicalEvent` is `PreEvent`, `ActiveEvent`, or `PostEvent`.

## Example Usage (Newtonsoft.Json or JsonUtility)
```csharp
var pkg = JsonUtility.FromJson<PbsAnnotationPackage>(File.ReadAllText(pbsJsonPath));
var hits = PbsEyeTrackingQuery.EvaluateGaze(pkg, gazeUv, videoPlayer.time, paddingUv: 0.02f);
```

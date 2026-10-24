import torch

torch.set_num_threads(1)


class SileroVadSegmenter:

    def __init__(self):
        self._model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad', model='silero_vad',  # force_reload=True
        )
        (self._get_speech_segments, _, self._read_audio, *_) = utils

    def __call__(self, filepath: str, min_silence_dur: float = 0.1,
                 max_segment_dur: int | float | None = None,
                 target_segment_dur: int | float | None = None,
                 border_silence: float = 0.3) -> list[tuple[float, float]]:
        sampling_rate = 16000
        wave = self._read_audio(filepath, sampling_rate=sampling_rate)
        max_segment_dur = float('inf') if max_segment_dur is None else max_segment_dur
        predicted_frame_segments = self._get_speech_segments(
            wave, self._model, sampling_rate=sampling_rate,
            max_speech_duration_s=max_segment_dur,
            min_silence_duration_ms=min_silence_dur * 1000,
        )
        predicted_segments = [(seg["start"] / sampling_rate, seg["end"] / sampling_rate) for seg in
                              predicted_frame_segments]
        wav_dur = len(wave) / sampling_rate
        if target_segment_dur is not None:
            predicted_segments = self._divide_and_conquer(predicted_segments, max_duration=target_segment_dur)
        intervals = self._define_speech_intervals(predicted_segments, wav_dur, border_silence)
        return intervals

    @staticmethod
    def _divide_and_conquer(predicted_segments: list[tuple[float, float]],
                            max_duration: float) -> list[tuple[float, float]]:

        if not predicted_segments:
            return []

        def split_is_needed(segments: list[tuple[float, float]]) -> bool:
            return (segments[-1][1] - segments[0][0] > max_duration) and len(segments) > 1

        def re_segment_recursively(segments) -> None:
            if not split_is_needed(segments):
                refined_segment = (segments[0][0], segments[-1][1])
                refined_segments.append(refined_segment)
                return
            pauses = [(s[1], segments[n + 1][0]) for n, s in enumerate(segments[:-1])]
            max_pause = max(pauses, key=lambda x: x[1] - x[0])
            left_segments = [seg for seg in segments if seg[1] <= max_pause[0]]  # [x1, p1, x2], p_max, x3, p3, x4
            right_segments = [seg for seg in segments if seg[0] >= max_pause[1]]  # x1, p1, x2, p_max, [x3, p3, x4]
            re_segment_recursively(left_segments)
            re_segment_recursively(right_segments)

        refined_segments = []
        re_segment_recursively(predicted_segments)
        assert refined_segments[0][0] == predicted_segments[0][0]
        assert refined_segments[-1][1] == predicted_segments[-1][1]
        refined_segments.sort(key=lambda x: x[0])
        print(f"- Reduced number of segments from {len(predicted_segments)} to {len(refined_segments)}")
        return refined_segments

    @staticmethod
    def _define_speech_intervals(
            predicted_segments: list[tuple[float, float]],
            wav_dur: float,
            border_silence: float,
    ) -> list[tuple[float, float]]:
        """
        Extend beginning and end of each segment to include some pause before/after speech.
        Length of non-speech at boundaries is defined by `border_silence` (max).
        """
        normalized_segments = []
        for i, (start, end) in enumerate(predicted_segments):
            # Add preceding silence
            if i == 0:
                start = max(0.0, start - border_silence)
            else:
                preceding_silence = start - predicted_segments[i - 1][1]
                start = start - min(border_silence, preceding_silence / 2)
            # Add succeeding silence
            if i == len(predicted_segments) - 1:
                end = min(wav_dur, end + border_silence)
            else:
                succeeding_silence = predicted_segments[i + 1][0] - end
                end = end + min(border_silence, succeeding_silence / 2)
            normalized_segments.append((round(start, 3), round(end, 3)))
        return normalized_segments

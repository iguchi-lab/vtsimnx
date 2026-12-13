"""成果物取得クライアント（manifest / schema キャッシュ付き）。"""
from __future__ import annotations

from .store import HttpArtifactStore

# 公開 API 互換: 実装は HttpArtifactStore に集約
class ArtifactClient(HttpArtifactStore):
    """
    同一 artifact_dir に対する取得をまとめる。

    - manifest / schema をキャッシュし、系列を複数取るときの再 GET を減らす
    - 公開関数 get_artifact_file / get_artifact_bytes の実装基盤
    """


__all__ = ["ArtifactClient"]
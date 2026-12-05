from dataclasses import dataclass

from SourceIO.library.shared.vector_types import Vector3
from SourceIO.library.utils import Buffer


@dataclass(slots=True)
class AimAtRule:
    parent: int
    target: int
    aim: Vector3[float]
    up: Vector3[float]
    position: Vector3[float]

    @classmethod
    def from_buffer(cls, buffer: Buffer):
        return cls(*buffer.read_fmt('2i'), *(buffer.read_fmt('3f') for _ in range(3)))

from typing import List

from pydantic import BaseModel


class Config(BaseModel):
    n: list[int]
    burn_in_steps: int
    runs: int
    functions: List[str]


class Results(BaseModel):
    config: Config
    results: dict[str, List[float]]

    def check_integrity(self) -> bool:
        expected_length = len(self.config.n)
        for _, value in self.results.items():
            if not (value == expected_length):
                return False
        return True

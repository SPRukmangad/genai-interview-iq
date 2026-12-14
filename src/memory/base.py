from abc import ABC, abstractmethod


class BaseMemory(ABC):
    @abstractmethod
    def add_interaction(
        self,
        interaction: dict,
    ):
        pass

    @abstractmethod
    def get_history(self):
        pass

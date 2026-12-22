from abc import ABC, abstractmethod


class PhysicsSystem(ABC):

    @abstractmethod
    def residuals(self, derivatives, *, coefficients=None):
        raise NotImplementedError

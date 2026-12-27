from cfd_pinn.physics import rbc_equations
from cfd_pinn.physics.physics_system import PhysicsSystem

class IncompressibleLESRBC(PhysicsSystem):
    def residuals(self, derivatives, *, coefficients=None, active=None):
        """Assemble RBC equations from physical values and manual derivatives."""
        return rbc_equations.residuals(derivatives, coefficients, active=active)


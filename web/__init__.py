"""Web deployment layer for the fingerprint liveness (PAD) project.

This package is an additive deployment layer on top of src/ - it contains
no inference, preprocessing, training, calibration, or metrics logic of its
own. See web/README (in the root README.md's "Web Application" section) for
usage and web/backend/inference_service.py for exactly how it reuses src/.
"""

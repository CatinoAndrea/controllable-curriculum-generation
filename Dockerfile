FROM nvcr.io/nvidia/jax:23.10-py3
WORKDIR /repo
COPY requirements.txt /tmp/requirements.txt
RUN python -c "from importlib.metadata import version; print('jax=='+version('jax')); print('jaxlib=='+version('jaxlib'))" > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt
ENV PYTHONPATH=/repo:/repo/vendor PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false NUMBA_CACHE_DIR=/tmp/numba-cache
CMD ["bash"]

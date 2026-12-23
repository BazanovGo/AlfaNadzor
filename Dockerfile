FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN python -m pip install --no-cache-dir ".[agent]" && useradd --create-home analyst && chown analyst /app
USER analyst
RUN fw setup --quotes demo
ENTRYPOINT ["fw"]
CMD ["doctor", "--json"]

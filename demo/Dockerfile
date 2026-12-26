FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sarvam_voice ./sarvam_voice
COPY workflow.yml ./workflow.yml

ENV DEMO_HOST=0.0.0.0
ENV PORT=8080
ENV DEMO_DAILY_CAP_INR=25
ENV DEMO_VISITOR_TURNS=5
ENV DEMO_VISITOR_RPM=3
ENV DEMO_TRUST_PROXY=1

EXPOSE 8080
CMD ["python", "-m", "sarvam_voice.demo"]

# 1. Build React frontend

FROM node:18 AS frontend-build

WORKDIR /app/react-app

COPY react-app/package*.json ./
RUN npm install

COPY react-app/ .
RUN npm run build

# 2. Python backend

FROM python:3.11

WORKDIR /app

RUN pip install --upgrade pip

COPY . .

COPY src/data_science_crew /app/data_science_crew


RUN pip install .


COPY --from=frontend-build /app/react-app/build ./build

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-10000}"]
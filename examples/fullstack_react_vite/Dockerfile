# ==============================================================================
# Stage 1: Build React + Vite Single Page Application (SPA)
# ==============================================================================
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Compile RudyLang C11 Native Executable
# ==============================================================================
FROM alpine:3.19 AS backend-builder
RUN apk add --no-cache gcc g++ musl-dev make cmake git

WORKDIR /app
COPY CMakeLists.txt ./
COPY include/ ./include/
COPY src/ ./src/
COPY third_party/ ./third_party/

RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --config Release

# ==============================================================================
# Stage 3: Ultra-Lean Production Container Image (< 30 MB)
# ==============================================================================
FROM alpine:3.19 AS runtime
RUN apk add --no-cache libgcc libstdc++

WORKDIR /rudy-app

# Copy compiled binary
COPY --from=backend-builder /app/build/rudy /usr/local/bin/rudy

# Copy server script and compiled frontend SPA dist
COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist/ ./frontend/dist/

EXPOSE 8080

# Launch Rudy C11 REST & Static SPA Server
CMD ["rudy", "backend/server.rdy"]

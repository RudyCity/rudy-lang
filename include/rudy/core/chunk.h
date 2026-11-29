#ifndef RUDY_CHUNK_H
#define RUDY_CHUNK_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#include <stdio.h>

typedef struct {
    int count;
    int capacity;
    uint8_t* code;
    int* lines;
    ValueArray constants;
} Chunk;

void initChunk(Chunk* chunk);
void freeChunk(Chunk* chunk);
void writeChunk(Chunk* chunk, uint8_t byte, int line);
int addConstant(Chunk* chunk, Value value);

bool serializeChunk(Chunk* chunk, const char* filepath);
/* Writes the chunk through an already-open stream. Does not flush or close it:
 * the caller owns the stream and must check fflush()/fclose() itself. Returns
 * false as soon as a write fails (a short fwrite is a failure). */
bool serializeChunkToFile(Chunk* chunk, FILE* f);
bool deserializeChunk(Chunk* chunk, const char* filepath);
/* Reads a chunk from an already-open stream positioned at its first byte. Does
 * not close it; the caller owns the stream. */
bool deserializeChunkFromFile(Chunk* chunk, FILE* f);

void disassembleChunk(Chunk* chunk, const char* name);
int disassembleInstruction(Chunk* chunk, int offset);

#endif // RUDY_CHUNK_H

#ifndef RUDY_CHUNK_H
#define RUDY_CHUNK_H

#include "rudy/common.h"
#include "rudy/core/value.h"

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
bool deserializeChunk(Chunk* chunk, const char* filepath);

void disassembleChunk(Chunk* chunk, const char* name);
int disassembleInstruction(Chunk* chunk, int offset);

#endif // RUDY_CHUNK_H

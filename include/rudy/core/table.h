#ifndef RUDY_TABLE_H
#define RUDY_TABLE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

typedef struct {
    ObjString* key;
    Value value;
} Entry;

typedef struct {
    int count;
    int capacity;
    Entry* entries;
} Table;

void initTable(Table* table);
void freeTable(Table* table);
bool tableGet(Table* table, ObjString* key, Value* value);
bool tableSet(Table* table, ObjString* key, Value value);
bool tableDelete(Table* table, ObjString* key);
void tableAddAll(Table* from, Table* to);
ObjString* tableFindString(Table* table, const char* chars, int length, uint32_t hash);
Entry* tableFindEntry(Table* table, ObjString* key);
void tableRemoveWhite(Table* table);
void markTable(Table* table);

#endif // RUDY_TABLE_H

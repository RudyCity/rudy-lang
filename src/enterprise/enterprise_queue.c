#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rudy/enterprise/enterprise_queue.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#define MAX_QUEUES 32
#define MAX_QUEUE_ITEMS 512
#define MAX_TOPICS 32

typedef struct {
    int id;
    char payload[512];
    char headers[128];
    int retryCount;
    bool isProcessed;
} QueueMessage;

typedef struct {
    char name[64];
    int maxSize;
    int maxRetries;
    char dlqName[64];
    QueueMessage items[MAX_QUEUE_ITEMS];
    int head;
    int tail;
    int count;
    int totalPublished;
    int totalAcked;
    int totalNacked;
    int totalDlq;
} MessageQueue;

static MessageQueue queues[MAX_QUEUES];
static int queueCount = 0;

typedef struct {
    char topicName[64];
    char groups[8][64];
    int groupCount;
    int totalMessages;
} TopicEntry;

static TopicEntry topics[MAX_TOPICS];
static int topicCount = 0;

static int getQueueIndex(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < queueCount; i++) {
        if (strcmp(queues[i].name, name) == 0) return i;
    }
    return -1;
}

void initEnterpriseQueue(void) {
    queueCount = 0;
    topicCount = 0;
}

Value queueCreate(const char* name, int maxSize, int maxRetries, const char* dlqName) {
    if (!name) return BOOL_VAL(false);
    int idx = getQueueIndex(name);
    if (idx < 0) {
        if (queueCount >= MAX_QUEUES) return BOOL_VAL(false);
        idx = queueCount++;
        strncpy(queues[idx].name, name, 63);
        queues[idx].name[63] = '\0';
    }

    queues[idx].maxSize = (maxSize > 0 && maxSize <= MAX_QUEUE_ITEMS) ? maxSize : MAX_QUEUE_ITEMS;
    queues[idx].maxRetries = (maxRetries > 0) ? maxRetries : 3;
    if (dlqName) {
        strncpy(queues[idx].dlqName, dlqName, 63);
        queues[idx].dlqName[63] = '\0';
    } else {
        snprintf(queues[idx].dlqName, 64, "%s.dlq", name);
    }

    queues[idx].head = 0;
    queues[idx].tail = 0;
    queues[idx].count = 0;
    queues[idx].totalPublished = 0;
    queues[idx].totalAcked = 0;
    queues[idx].totalNacked = 0;
    queues[idx].totalDlq = 0;

    return BOOL_VAL(true);
}

Value queuePush(const char* name, const char* payload, const char* headersJson) {
    int idx = getQueueIndex(name);
    if (idx < 0) {
        queueCreate(name, 500, 3, NULL);
        idx = getQueueIndex(name);
    }
    if (idx < 0) return BOOL_VAL(false);

    MessageQueue* q = &queues[idx];
    if (q->count >= q->maxSize) {
        return BOOL_VAL(false); // Queue is full
    }

    QueueMessage* msg = &q->items[q->tail];
    q->tail = (q->tail + 1) % q->maxSize;
    q->count++;
    q->totalPublished++;

    msg->id = q->totalPublished;
    strncpy(msg->payload, payload ? payload : "", 511);
    msg->payload[511] = '\0';
    strncpy(msg->headers, headersJson ? headersJson : "{}", 127);
    msg->headers[127] = '\0';
    msg->retryCount = 0;
    msg->isProcessed = false;

    return INT_VAL(msg->id);
}

Value queuePop(const char* name) {
    int idx = getQueueIndex(name);
    if (idx < 0 || queues[idx].count == 0) {
        return NONE_VAL;
    }

    MessageQueue* q = &queues[idx];
    QueueMessage* msg = &q->items[q->head];
    q->head = (q->head + 1) % q->maxSize;
    q->count--;

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("id", 2)), INT_VAL(msg->id));
    dictSet(dict, OBJ_VAL(copyString("payload", 7)), OBJ_VAL(copyString(msg->payload, (int)strlen(msg->payload))));
    dictSet(dict, OBJ_VAL(copyString("headers", 7)), OBJ_VAL(copyString(msg->headers, (int)strlen(msg->headers))));
    dictSet(dict, OBJ_VAL(copyString("retry_count", 11)), INT_VAL(msg->retryCount));
    pop();

    return OBJ_VAL(dict);
}

Value queueAck(const char* name, int messageId) {
    (void)messageId;
    int idx = getQueueIndex(name);
    if (idx < 0) return BOOL_VAL(false);
    queues[idx].totalAcked++;
    return BOOL_VAL(true);
}

Value queueNack(const char* name, int messageId, bool requeue) {
    (void)messageId;
    int idx = getQueueIndex(name);
    if (idx < 0) return BOOL_VAL(false);
    MessageQueue* q = &queues[idx];
    q->totalNacked++;

    if (!requeue) {
        q->totalDlq++;
    }
    return BOOL_VAL(true);
}

Value queueSize(const char* name) {
    int idx = getQueueIndex(name);
    if (idx < 0) return INT_VAL(0);
    return INT_VAL(queues[idx].count);
}

Value queueStats(const char* name) {
    int idx = getQueueIndex(name);
    if (idx < 0) {
        queueCreate(name, 500, 3, NULL);
        idx = getQueueIndex(name);
    }

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    if (idx >= 0) {
        MessageQueue* q = &queues[idx];
        dictSet(dict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(q->name, (int)strlen(q->name))));
        dictSet(dict, OBJ_VAL(copyString("depth", 5)), INT_VAL(q->count));
        dictSet(dict, OBJ_VAL(copyString("max_size", 8)), INT_VAL(q->maxSize));
        dictSet(dict, OBJ_VAL(copyString("published", 9)), INT_VAL(q->totalPublished));
        dictSet(dict, OBJ_VAL(copyString("acked", 5)), INT_VAL(q->totalAcked));
        dictSet(dict, OBJ_VAL(copyString("nacked", 6)), INT_VAL(q->totalNacked));
        dictSet(dict, OBJ_VAL(copyString("dlq_count", 9)), INT_VAL(q->totalDlq));
        dictSet(dict, OBJ_VAL(copyString("dlq_target", 10)), OBJ_VAL(copyString(q->dlqName, (int)strlen(q->dlqName))));
    }
    pop();
    return OBJ_VAL(dict);
}

Value topicPublish(const char* topicName, const char* payload, const char* headersJson) {
    if (!topicName) return BOOL_VAL(false);
    int tIdx = -1;
    for (int i = 0; i < topicCount; i++) {
        if (strcmp(topics[i].topicName, topicName) == 0) {
            tIdx = i;
            break;
        }
    }
    if (tIdx < 0) {
        if (topicCount >= MAX_TOPICS) return BOOL_VAL(false);
        tIdx = topicCount++;
        strncpy(topics[tIdx].topicName, topicName, 63);
        topics[tIdx].topicName[63] = '\0';
        topics[tIdx].groupCount = 0;
        topics[tIdx].totalMessages = 0;
    }

    topics[tIdx].totalMessages++;

    char qName[128];
    snprintf(qName, sizeof(qName), "topic_%s", topicName);
    return queuePush(qName, payload, headersJson);
}

Value topicSubscribe(const char* topicName, const char* consumerGroup) {
    if (!topicName || !consumerGroup) return BOOL_VAL(false);
    char qName[128];
    snprintf(qName, sizeof(qName), "topic_%s", topicName);
    return queuePop(qName);
}

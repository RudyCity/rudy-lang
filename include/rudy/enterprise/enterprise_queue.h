#ifndef RUDY_ENTERPRISE_QUEUE_H
#define RUDY_ENTERPRISE_QUEUE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

void initEnterpriseQueue(void);
Value queueCreate(const char* name, int maxSize, int maxRetries, const char* dlqName);
Value queuePush(const char* name, const char* payload, const char* headersJson);
Value queuePop(const char* name);
Value queueAck(const char* name, int messageId);
Value queueNack(const char* name, int messageId, bool requeue);
Value queueSize(const char* name);
Value queueStats(const char* name);
Value topicPublish(const char* topicName, const char* payload, const char* headersJson);
Value topicSubscribe(const char* topicName, const char* consumerGroup);

#endif // RUDY_ENTERPRISE_QUEUE_H

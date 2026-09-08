#ifndef RUDY_SKILLS_CLI_H
#define RUDY_SKILLS_CLI_H

#include "rudy/common.h"

typedef struct {
    const char* name;
    const char* shortName;
    const char* title;
    const char* summary;
    const char* whenToUse;
} RudySkillInfo;

/* Access registered skills */
int getRudySkillCount(void);
const RudySkillInfo* getRudySkill(int index);
const RudySkillInfo* findRudySkill(const char* query);

/* CLI actions */
void printSkillsList(void);
void printSkillsHelp(void);
int printSkillContent(const char* skillQuery);
int installSkillToProject(const char* skillQuery, const char* targetDir);
int installAllSkillsToProject(const char* targetDir);
int handleSkillsCommand(int argc, const char* argv[]);

/* Examples & Codebase Setup */
const char* findRudyExamplesDir(void);
int setExamplesToProject(const char* targetDir, bool forceDownload);
int setExamplesToProjectEx(const char* targetDir, bool forceDownload, bool asRudyExamples);
int downloadExamplesToProject(const char* targetDir);

#endif // RUDY_SKILLS_CLI_H

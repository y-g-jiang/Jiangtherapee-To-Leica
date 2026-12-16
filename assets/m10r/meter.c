/* Process-isolated, deterministic M10-R stills meter. No file paths,
   image metadata or machine code accepted from callers. Fixed-length I/O. */
#include <io.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <unicorn/unicorn.h>
#include "verified_meter.h"
#define BASE 0x40000000u
#define CTRL (BASE+0x80000)
#define STATS (BASE+0x90000)
#define READY (BASE+0x7fff0)
#define CHECK(op) do{if((op)!=UC_ERR_OK)return __LINE__;}while(0)
static void skip_logger(uc_engine *u,uint64_t addr,uint32_t size,void *arg){
    uint32_t lr;
    if (uc_reg_read(u,UC_ARM_REG_LR,&lr)==UC_ERR_OK) uc_reg_write(u,UC_ARM_REG_PC,&lr);
}
static int run(uc_engine *u,uint32_t address){
    uint32_t lr=READY,sp=BASE+0x1f0000,pc=0;
    CHECK(uc_reg_write(u,UC_ARM_REG_LR,&lr));
    CHECK(uc_reg_write(u,UC_ARM_REG_SP,&sp));
    CHECK(uc_emu_start(u,BASE+address,READY,0,12000000));
    CHECK(uc_reg_read(u,UC_ARM_REG_PC,&pc));
    return pc==READY ? 0 : 1;
}
int main(void){
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
    int16_t brightness;
    static uint16_t rgb[64][64][3];
    static uint32_t stats[64][80][4];
    if(fread(&brightness,2,1,stdin)!=1 || brightness < -4096 || brightness > 4096 ||
       fread(rgb,sizeof(rgb),1,stdin)!=1 || fgetc(stdin)!=EOF) return 2;
    for(int y=0;y<64;y++) for(int x=0;x<64;x++){
        stats[y][x][0]=2;
        for(int k=0;k<3;k++){
            if(rgb[y][x][k]>16383)return 3;
            stats[y][x][k+1]=rgb[y][x][k]*2u;
        }
    }
    uc_engine *u=NULL;
    uc_hook h;
    CHECK(uc_open(UC_ARCH_ARM,UC_MODE_ARM,&u));
    CHECK(uc_mem_map(u,BASE,0x200000,UC_PROT_ALL));
    CHECK(uc_mem_write(u,BASE,program,sizeof(program)));
    uint32_t ctrl[]={4096,64,64,STATS,0,1}, cp=0xf00000, fp=0x40000000, ptr=CTRL, one=1;
    CHECK(uc_reg_write(u,UC_ARM_REG_C1_C0_2,&cp));
    CHECK(uc_reg_write(u,UC_ARM_REG_FPEXC,&fp));
    CHECK(uc_hook_add(u,&h,UC_HOOK_CODE,skip_logger,NULL,BASE+0xded4,BASE+0xded4));
    if(run(u,0xb698)) return 4;
    CHECK(uc_mem_write(u,CTRL,ctrl,sizeof(ctrl)));
    CHECK(uc_mem_write(u,CTRL+0x36,&brightness,2));
    CHECK(uc_mem_write(u,CTRL+0x4c,cal,sizeof(cal)));
    CHECK(uc_mem_write(u,STATS,&one,4));
    CHECK(uc_mem_write(u,STATS+0x180,stats,sizeof(stats)));
    CHECK(uc_reg_write(u,UC_ARM_REG_R0,&ptr));
    if(run(u,0xb13c)) return 5;
    uint32_t gains[3];
    CHECK(uc_mem_read(u,CTRL+0x5c+0x274,gains,sizeof(gains)));
    CHECK(uc_close(u));
    return fwrite(gains,sizeof(gains),1,stdout)==1?0:6;
}

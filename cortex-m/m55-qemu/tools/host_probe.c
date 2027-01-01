/* Run a plan on the host: fast and slow arena peaks and the checksum the firmware prints. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "tigris.h"
#include "tigris_loader.h"
#include "tigris_mem.h"
#include "tigris_executor.h"
#include "tigris_iface.h"
#include "tigris_kernels_s8.h"

static uint8_t *load_file(const char *p, uint32_t *n){
    FILE *f=fopen(p,"rb"); if(!f)return NULL; fseek(f,0,SEEK_END); long l=ftell(f); fseek(f,0,SEEK_SET);
    uint8_t *b=malloc(l); if(fread(b,1,l,f)!=(size_t)l){free(b);fclose(f);return NULL;} fclose(f); *n=(uint32_t)l; return b;
}
int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s plan.tgrs slow_bytes\n",argv[0]);return 2;}
    uint32_t fsz; uint8_t*fb=load_file(argv[1],&fsz); if(!fb){fprintf(stderr,"load fail\n");return 2;}
    tigris_plan_t plan;
    if(tigris_plan_load(fb,fsz,&plan)!=TIGRIS_OK){fprintf(stderr,"plan load fail\n");return 2;}
    uint32_t slow_size=(uint32_t)atol(argv[2]);
    uint32_t fast_size=tigris_fast_arena_required(&plan);
    uint16_t nt=plan.header->num_tensors;
    void*fast=aligned_alloc(64,(fast_size+63u)&~63u), *slow=aligned_alloc(64,(slow_size+63u)&~63u); void**ptrs=malloc(nt*sizeof(void*));
    tigris_mem_t mem;
    if(tigris_mem_init(&mem,ptrs,nt,fast,fast_size,slow,slow_size)!=TIGRIS_MEM_OK){printf("MEM_INIT_FAIL\n");return 1;}
    for(uint8_t i=0;i<plan.header->num_model_inputs;i++){
        uint16_t t=plan.model_inputs[i]; uint32_t sz=plan.tensors[t].size_bytes;
        if(tigris_input_alloc(&plan,&mem,t)!=TIGRIS_OK){printf("INPUT_ALLOC_FAIL\n");return 1;} int8_t*d=ptrs[t];
        for(uint32_t j=0;j<sz;j++) d[j]=(int8_t)(((j*73u+17u)%201u)-100u);
    }
    size_t wss=tigris_executor_workspace_required(&plan); void*ws=malloc(wss);
    tigris_exec_stats_t st;
    tigris_exec_error_t e=tigris_run_with_workspace_buffer(&plan,&mem,tigris_dispatch_kernel_s8,NULL,&st,ws,wss);
    if(e!=TIGRIS_EXEC_OK){printf("EXEC_FAIL %s\n",tigris_exec_error_str(e));return 1;}
    uint16_t o=plan.model_outputs[0]; const uint8_t*out=ptrs[o]; uint32_t n=plan.tensors[o].size_bytes, csum=0;
    for(uint32_t j=0;j<n;j++) csum+=out[j]*(j+1u);
    printf("OUTPUT n=%u checksum=%d\nARENA fast_peak=%u slow_peak=%u total=%u bytes (fast_cap=%u slow_cap=%u)\n",
           n, (int32_t)csum, mem.fast_peak, mem.slow_peak, mem.fast_peak+mem.slow_peak, fast_size, slow_size);
    return 0;
}

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';

const editions = JSON.parse(readFileSync('scripts/library-metadata.json','utf8'));
const template = readFileSync('public/index.html','utf8');
const origin = 'https://www.xbelievers.com';
const page = code => origin + (code === 'zh' ? '/' : '/'+code+'/');
const escape = str => str.replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;');

for (const [code,lang,locale,heading,description] of editions) {
  const title = escape(heading);
  const image = origin+'/assets/share/library-'+code+'.jpg';
  const tags = [
    '<title>'+title+'</title>',
    '<meta name="description" content="'+escape(description)+'">',
    '<link rel="canonical" href="'+page(code)+'">',
    ...editions.map(([id,language])=>'<link rel="alternate" hreflang="'+language+'" href="'+page(id)+'">'),
    '<link rel="alternate" hreflang="x-default" href="'+page('zh')+'">'
  ];
  const social = {'og:site_name':title,'og:type':'website','og:locale':locale,'og:title':title,
    'og:description':escape(description),'og:url':page(code),'og:image':image,'og:image:type':'image/jpeg',
    'og:image:width':'1200','og:image:height':'630','og:image:alt':title,'twitter:card':'summary_large_image',
    'twitter:title':title,'twitter:description':escape(description),'twitter:image':image,'twitter:image:alt':title};
  for (const [key,value] of Object.entries(social)) {
    tags.push('<meta '+(key.startsWith('og:')?'property':'name')+'="'+key+'" content="'+value+'">');
  }
  const dir = code==='zh'?'public':'public/'+code;
  mkdirSync(dir,{recursive:true});
  writeFileSync(dir+'/index.html',template.replace(/<!-- library-meta -->[\s\S]*?<!-- \/library-meta -->/,
    '<!-- library-meta -->\n'+tags.join('\n')+'\n<!-- /library-meta -->').replace('<html lang="zh-CN">','<html lang="'+lang+'"'+(['ar','he'].includes(code)?' dir="rtl"':'')+'>'));
}

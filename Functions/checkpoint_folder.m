function folder=checkpoint_folder(root,out)
% Hash sources, inputs and runtime so results from different setups never mix.
digest=java.security.MessageDigest.getInstance('SHA-256');
files=[dir(fullfile(root,'*.m')); ...
       dir(fullfile(root,'Functions','*.m')); ...
       dir(fullfile(root,'Run_test','*.m')); ...
       dir(fullfile(root,'Run_test','optional','*.m')); ...
       dir(fullfile(root,'Data','*.zip'))];
for i=1:numel(files)
    f=fopen(fullfile(files(i).folder,files(i).name),'rb'); assert(f>=0);
    content=fread(f,Inf,'*uint8'); fclose(f);
    digest.update(typecast(content,'int8'));
end
[~,host]=system('hostname'); info=ver;
runtime=[version computer host strjoin({info.Version},',')];
digest.update(typecast(uint8(runtime),'int8'));
hash=lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
if nargin<2, out=fullfile(root,'results'); end
folder=fullfile(out,'checkpoints',hash);
if ~isfolder(folder), mkdir(folder); end
end

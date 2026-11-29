function [X,y,g]=load_real_data(root,spam)
% Open bundled inputs in a private temporary folder for each call.
archives=fullfile(root,'Data');
data=tempname;
mkdir(data);
cleanup=onCleanup(@() rmdir(data,'s')); %#ok<NASGU>
if spam
    unzip(fullfile(archives,'spam.zip'),data); D=readmatrix(fullfile(data,'spambase.data'),'FileType','text','Delimiter',',');
    assert(isequal(size(D),[4601 58])); X=D(:,1:57); y=2*D(:,58)-1; g=1+(y<0);
else
    unzip(fullfile(archives,'wine.zip'),data);
    R=readmatrix(fullfile(data,'winequality-red.csv'),'Delimiter',';','NumHeaderLines',1);
    W=readmatrix(fullfile(data,'winequality-white.csv'),'Delimiter',';','NumHeaderLines',1);
    assert(isequal(size(R),[1599 12]) && isequal(size(W),[4898 12]));
    D=[R;W]; X=D(:,1:11); y=D(:,12); g=[ones(size(R,1),1);2*ones(size(W,1),1)];
end
assert(all(isfinite(D),'all'));
end
